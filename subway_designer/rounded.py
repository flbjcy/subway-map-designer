"""Learned station refinement and exact octilinear/circular-arc edge decoder."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from .model import EncoderBlock
from .losses import norm,point_segment_distance,separation_penalty,proper_crossings,route_triples
from .principles import design_losses,WEIGHTS

class RoundedRefiner(nn.Module):
    def __init__(self,width=256,layers=4,heads=8):
        super().__init__();self.embed=nn.Linear(15,width)
        self.blocks=nn.ModuleList([EncoderBlock(width,heads,.1,stable=True) for _ in range(layers)])
        self.offset=nn.Linear(width,2);nn.init.zeros_(self.offset.weight);nn.init.zeros_(self.offset.bias)
        self.routing=nn.Sequential(nn.Linear(width*2+6,width),nn.SiLU(),nn.Linear(width,2))
        nn.init.zeros_(self.routing[-1].weight);nn.init.zeros_(self.routing[-1].bias)
    def forward(self,p,batch,g):
        h=self.embed(torch.cat([p,batch['geo'],batch['features'],batch['rich_features']],-1))
        for block in self.blocks:h=block(h,batch)
        q=(p+.12*self.offset(h).tanh())[0,:len(g.ids)]
        e=g.edges.to(q.device);a,b=q[e[:,0]],q[e[:,1]];delta=b-a
        diagonal=delta.sign()*delta.abs().amin(-1,keepdim=True)
        corners=torch.stack([a+diagonal,b-diagonal,torch.stack([a[:,0],b[:,1]],-1),torch.stack([b[:,0],a[:,1]],-1)],1)
        ha,hb=h[0,e[:,0]],h[0,e[:,1]];context=torch.cat([ha+hb,(ha-hb).abs()],-1)[:,None].expand(-1,4,-1)
        mid=(a+b)/2
        l1=norm(corners-a[:,None]);l2=norm(b[:,None]-corners)
        features=torch.cat([corners-mid[:,None],delta.abs()[:,None].expand(-1,4,-1),l1[...,None]+l2[...,None],(l1-l2).abs()[...,None]],-1)
        scores=self.routing(torch.cat([context,features],-1))
        # Symmetric candidate features preserve behavior when an edge is reversed.
        logits=scores[...,0]-.25*(l1+l2)/norm(delta)[:,None].clamp_min(.01)
        prob=F.softmax(logits/.5,dim=-1);choice=logits.argmax(-1)
        hard=F.one_hot(choice,4).to(prob.dtype)
        weights=hard+prob-prob.detach() if self.training else hard
        corner=(weights[...,None]*corners).sum(1)
        fraction=.1+.3*(weights*scores[...,1].sigmoid()).sum(1)
        return q,dict(a=a,b=b,corner=corner,fraction=fraction,choice=choice)

def curve_geometry(route,arc_samples=7):
    a,b,c=route['a'],route['b'],route['corner'];u=c-a;v=b-c
    lu=torch.linalg.vector_norm(u,dim=-1).clamp_min(1e-12);lv=torch.linalg.vector_norm(v,dim=-1).clamp_min(1e-12)
    un=u/lu[:,None];vn=v/lv[:,None];cross=un[:,0]*vn[:,1]-un[:,1]*vn[:,0]
    dot=(un*vn).sum(-1).clamp(-.999999,.999999)
    theta=dot.acos();active=(lu>1e-6)&(lv>1e-6)&(cross.abs()>1e-5)
    sign=torch.where(cross>=0,1.,-1.)
    trim=route['fraction']*torch.minimum(lu,lv)*active
    radius=trim/torch.tan(theta/2).clamp_min(1e-5)
    start=c-un*trim[:,None];end=c+vn*trim[:,None]
    normal=torch.stack([-un[:,1],un[:,0]],-1)*sign[:,None]
    center=start+normal*radius[:,None]
    radial=start-center
    ts=torch.linspace(0,1,arc_samples,device=a.device,dtype=a.dtype)
    angle=theta[:,None]*sign[:,None]*ts
    co,si=angle.cos(),angle.sin()
    arc=center[:,None]+torch.stack([radial[:,0,None]*co-radial[:,1,None]*si,radial[:,0,None]*si+radial[:,1,None]*co],-1)
    # Degenerate candidate corners reduce exactly to a straight segment.
    straight=a[:,None]*(1-ts[None,:,None])+b[:,None]*ts[None,:,None]
    arc=torch.where(active[:,None,None],arc,straight)
    points=torch.cat([a[:,None],arc,b[:,None]],1)
    direct=(b-a)/norm(b-a)[:,None]
    first=torch.where((lu>1e-6)[:,None],un,direct);last=torch.where((lv>1e-6)[:,None],vn,direct)
    return dict(points=points,active=active,start=start,end=end,center=center,radius=radius,theta=theta*sign,first=first,last=last)

def routed_losses(q,route,g):
    parts=design_losses(q,g);curve=curve_geometry(route,arc_samples=5)
    e=g.edges.to(q.device);a,b=route['a'],route['b'];c=route['corner']
    # Encourage entire routes to continue straight, not only individual edge angles.
    lookup={tuple(sorted(edge)):i for i,edge in enumerate(g.edges.tolist())}
    triples=route_triples(g.routes,g.loops)
    if triples:
        ein=torch.tensor([lookup[tuple(sorted((a,b)))] for a,b,c in triples],device=q.device)
        eout=torch.tensor([lookup[tuple(sorted((b,c)))] for a,b,c in triples],device=q.device)
        middle=torch.tensor([b for a,b,c in triples],device=q.device)
        u=torch.where((e[ein,1]==middle)[:,None],curve['last'][ein],-curve['first'][ein])
        v=torch.where((e[eout,0]==middle)[:,None],curve['first'][eout],-curve['last'][eout])
        parts['route_tangent']=(1-(u*v).sum(-1)).clamp_min(0).mean()
    else:parts['route_tangent']=q.sum()*0
    direct=norm(b-a);legs=norm(c-a)+norm(b-c)
    parts['routing_detour']=((legs-direct)/direct.clamp_min(.02)).mean()
    # Smaller residual bends cost less; long bends cannot hide behind perfect axes.
    parts['routing_bend']=(torch.minimum(norm(c-a),norm(b-c))/legs.clamp_min(.02)).mean()
    points=curve['points'];gap=.35/math.sqrt(len(q));count=len(e)
    # Broad phase examines every edge-pair AABB. Selection is discrete; gradients
    # through selected curves remain continuous. No random collision subsampling.
    low=points.detach().amin(1);high=points.detach().amax(1)
    independent=(e[:,None,:]!=e[None,:,0,None]).all(-1)&(e[:,None,:]!=e[None,:,1,None]).all(-1)
    overlap=((torch.minimum(high[:,None],high[None])-torch.maximum(low[:,None],low[None]))>=-gap).all(-1)
    ga,gb=g.geo.to(q.device)[e[:,0]],g.geo.to(q.device)[e[:,1]]
    allowed=proper_crossings(ga[:,None],gb[:,None],ga[None],gb[None])
    pairs=(independent&overlap&~allowed).triu(1).nonzero()
    conflict=q.sum()*0
    for start in range(0,len(pairs),128):
        pair=pairs[start:start+128];x,y=points[pair[:,0]],points[pair[:,1]]
        penalty=separation_penalty(x[:,:-1,None],x[:,1:,None],y[:,None,:-1],y[:,None,1:],gap*.65)
        conflict=conflict+penalty.amax((-1,-2)).sum()
    parts['routed_collision']=conflict/max(1,count)
    clear=[]
    for start in range(0,len(q),64):
        idx=torch.arange(start,min(start+64,len(q)),device=q.device)
        distances=point_segment_distance(q[idx,None,None],points[None,:,:-1],points[None,:,1:]).amin(-1)
        mask=(idx[:,None]!=e[None,:,0])&(idx[:,None]!=e[None,:,1])
        clear.append((torch.relu(1-distances/(gap*.65)).square()*mask).amax(-1))
    parts['routed_station_clearance']=torch.cat(clear).mean()
    weights=dict(WEIGHTS,angle=.12,turning=.08,route_tangent=.35,routing_detour=.15,routing_bend=.12,routed_collision=1.,routed_station_clearance=.6)
    total=sum(v*weights.get(k,0) for k,v in parts.items())
    return total,parts

@torch.no_grad()
def export_paths(q,route,g):
    curve=curve_geometry(route,arc_samples=17);records=[]
    for i,edge in enumerate(g.edges.tolist()):
        a,b,c=[route[k][i].cpu().tolist() for k in ['a','b','corner']]
        r=dict(edge=edge,start=a,end=b,corner=c,rounded=bool(curve['active'][i]),points=curve['points'][i].cpu().tolist())
        if r['rounded']:
            r.update(arc_start=curve['start'][i].cpu().tolist(),arc_end=curve['end'][i].cpu().tolist(),center=curve['center'][i].cpu().tolist(),radius=float(curve['radius'][i]),sweep_angle=float(curve['theta'][i]))
        records.append(r)
    return dict(city=g.name,station_ids=g.ids,positions=q.cpu().tolist(),edges=g.edges.tolist(),routes=g.routes,loops=g.loops,colors=g.colors,paths=records,guarantee='Exact octilinear straight legs and circular arcs tangent to both legs. Fixed graph identities. No guarantee of globally crossing-free layout. Corners at graph vertices may remain sharp; interstation bends are rounded.')

@torch.no_grad()
def geometry_audit(q,route,g):
    curve=curve_geometry(route,arc_samples=17);errors=[]
    for v in [route['corner']-route['a'],route['b']-route['corner']]:
        dx,dy=v.unbind(-1);errors.append(torch.minimum(torch.minimum(dx.abs(),dy.abs()),(dx.abs()-dy.abs()).abs()).max())
    active=curve['active'];tangent=q.new_tensor(0.)
    if active.any():
        r1=curve['start']-curve['center'];r2=curve['end']-curve['center']
        tangent=torch.maximum((r1*curve['first']).sum(-1)[active].abs().max(),(r2*curve['last']).sum(-1)[active].abs().max())
    assert max(float(x) for x in errors)<1e-5 and float(tangent)<1e-5,'Invalid exact geometry'
    points=curve['points'];e=g.edges.to(q.device)
    independent=(e[:,None,:]!=e[None,:,0,None]).all(-1)&(e[:,None,:]!=e[None,:,1,None]).all(-1)
    low,high=points.amin(1),points.amax(1);overlap=(torch.minimum(high[:,None],high[None])>=torch.maximum(low[:,None],low[None])).all(-1)
    pairs=(independent&overlap).triu(1).nonzero();crossings=0
    for start in range(0,len(pairs),128):
        pair=pairs[start:start+128];x,y=points[pair[:,0]],points[pair[:,1]]
        crossings+=int(proper_crossings(x[:,:-1,None],x[:,1:,None],y[:,None,:-1],y[:,None,1:]).any((-1,-2)).sum())
    return dict(max_axis_residual=max(float(x) for x in errors),max_tangent_residual=float(tangent),sampled_curve_crossing_pairs=crossings,rounded_corners=int(active.sum()),station_count=len(q),edge_count=len(e))
