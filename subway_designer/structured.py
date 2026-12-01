"""Shared-corridor decoder. Exact axis/diagonal paths, original station identities.

Junction positions are shared globally. Each corridor has at most one interior
corner between learned station anchors. Stations retain their order and have
positive bounded gap weights. Crossings are measured, never declared impossible.
"""
import collections, math
import torch
from torch import nn
import torch.nn.functional as F
from .model import EncoderBlock
from .data import Graph
from .losses import norm, cross, proper_crossings, point_segment_distance, separation_penalty, route_triples
from .straight import straight_losses, WEIGHTS, audit as station_audit
from .spacing import arc_intervals,spacing_terms,spacing_audit

class CorridorHeads(nn.Module):
    def __init__(self,width=256,layers=4,heads=8):
        super().__init__();self.embed=nn.Linear(15,width)
        self.blocks=nn.ModuleList([EncoderBlock(width,heads,0.,stable=True) for _ in range(layers)])
        self.out=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,5))
        nn.init.zeros_(self.out[-1].weight);nn.init.zeros_(self.out[-1].bias)
        with torch.no_grad():self.out[-1].bias[2]=-2.
    def forward(self,p,batch):
        h=self.embed(torch.cat([p,batch['geo'],batch['features'],batch['rich_features']],-1))
        for block in self.blocks:h=block(h,batch)
        values=self.out(h)[0];q=p[0]+.2*values[:,:2].tanh()
        # Fixed isotropic canvas removes reward for unbounded global expansion.
        center=(q.amax(0)+q.amin(0))/2;scale=(q.amax(0)-q.amin(0)).amax().clamp_min(.1)
        q=(q-center)/scale*1.7
        return dict(anchors=q,turn=values[:,2],corner=values[:,3],gap=values[:,4])

def topology(g):
    """Coarse physical chains. Shared tracks occur once, memberships split boundaries."""
    if hasattr(g,'_corridor_topology'):return g._corridor_topology
    n=len(g.ids);adj=[set() for _ in range(n)];members=collections.defaultdict(set)
    for a,b in g.edges.tolist():adj[a].add(b);adj[b].add(a)
    for line,(seq,loop) in enumerate(zip(g.routes,g.loops)):
        pairs=list(zip(seq,seq[1:]))
        if loop and seq[-1]!=seq[0]:pairs.append((seq[-1],seq[0]))
        for a,b in pairs:members[tuple(sorted((a,b)))].add(line)
    anchors={a for a in range(n) if len(adj[a])!=2}
    for a in range(n):
        if len(adj[a])==2:
            b,c=adj[a]
            if members[tuple(sorted((a,b)))]!=members[tuple(sorted((a,c)))]:anchors.add(a)
    remaining={tuple(sorted(e)) for e in g.edges.tolist()};chains=[]
    def walk(a,b):
        seq=[a,b];remaining.remove(tuple(sorted((a,b))))
        while b not in anchors and b!=seq[0]:
            nxt=next(x for x in adj[b] if x!=a);key=tuple(sorted((b,nxt)))
            if key not in remaining:break
            remaining.remove(key);seq.append(nxt);a,b=b,nxt
        chains.append(seq)
    for a in sorted(anchors,key=lambda i:g.ids[i]):
        for b in sorted(adj[a],key=lambda i:g.ids[i]):
            if tuple(sorted((a,b))) in remaining:walk(a,b)
    while remaining:walk(*min(remaining,key=lambda e:tuple(sorted(g.ids[i] for i in e))))
    # Split closed chains into at least three anchors, avoiding a zero-chord cycle.
    result=[]
    for seq in chains:
        if seq[0]==seq[-1]:
            body=seq[:-1];start=min(range(len(body)),key=lambda i:g.ids[body[i]])
            body=body[start:]+body[:start]
            if tuple(g.ids[i] for i in body[1:])>tuple(g.ids[i] for i in body[:0:-1]):body=[body[0]]+body[:0:-1]
            seq=body+[body[0]]
            count=len(seq)-1
            # A cycle rotation must retain existing interchanges as boundaries.
            cuts=sorted({0,count//3,2*count//3,count} |
                        {i for i,station in enumerate(body) if station in anchors})
            result.extend(seq[a:b+1] for a,b in zip(cuts,cuts[1:]));anchors.update(seq[i] for i in cuts)
        else:result.append(seq)
    result=[seq if g.ids[seq[0]]<g.ids[seq[-1]] else seq[::-1] for seq in result]
    represented={tuple(sorted((a,b))) for seq in result for a,b in zip(seq,seq[1:])}
    assert represented=={tuple(sorted(e)) for e in g.edges.tolist()}
    g._corridor_topology=dict(chains=result,anchors=anchors);return g._corridor_topology

def turn_labels(g,device):
    q=g.target.to(device);labels=q.new_zeros(len(q));mask=torch.zeros(len(q),dtype=torch.bool,device=device)
    for seq in topology(g)['chains']:
        if len(seq)<3:continue
        idx=torch.tensor(seq,device=device);v=q[idx[1:]]-q[idx[:-1]]
        cos=(v[1:]*v[:-1]).sum(-1)/(norm(v[1:])*norm(v[:-1]))
        labels[idx[1:-1]]=(cos<math.cos(math.radians(10))).float();mask[idx[1:-1]]=True
    return labels,mask

def split_chains(g,turn,teacher=None):
    result=[]
    for seq in topology(g)['chains']:
        candidates=[j for j in range(1,len(seq)-1) if float((teacher[seq[j]] if teacher is not None else turn[seq[j]].detach()))>(.5 if teacher is not None else 0.)]
        # At most one learned corner-anchor per two intermediate stations.
        if teacher is None:
            chosen=[]
            for j in sorted(candidates,key=lambda j:-float(turn[seq[j]].detach())):
                if all(abs(j-k)>=2 for k in chosen):chosen.append(j)
            candidates=sorted(chosen)
        cuts=[0]+candidates+[len(seq)-1]
        result.extend(seq[a:b+1] for a,b in zip(cuts,cuts[1:]))
    return result

def octilinear_corners(a,b):
    """Both shortest axis+diagonal paths between arbitrary shared endpoints."""
    d=b-a;ad=d.abs();diagonal=torch.sign(d)*ad.amin()
    return a+diagonal,b-diagonal

def place_chain(a,b,corner,gaps):
    # Placement needs actual arc length, not the epsilon-biased norm used in losses.
    length0=torch.linalg.vector_norm(corner-a);length1=torch.linalg.vector_norm(b-corner);total=length0+length1
    fractions=torch.cat([gaps.new_zeros(1),gaps.cumsum(0)/gaps.sum()])
    distance=fractions*total
    safe0=torch.where(length0>0,length0,torch.ones_like(length0));safe1=torch.where(length1>0,length1,torch.ones_like(length1))
    points=torch.where((distance<=length0)[:,None],a+(corner-a)*(distance/safe0)[:,None],
                       corner+(b-corner)*((distance-length0)/safe1)[:,None])
    # Exact endpoint assignment prevents epsilon norms from opening shared junctions.
    points=torch.cat([a[None],points[1:-1],b[None]])
    return points,distance,length0,total

def decode(g,heads,teacher=None):
    # Only the geometric construction uses float64. The Transformer stays float32.
    # Tiny corner-adjacent pieces otherwise amplify float32 cancellation into angles.
    anchors=heads['anchors'].double();chains=split_chains(g,heads['turn'],teacher);q=anchors.clone();edge_paths={};corner_losses=[]
    for seq in chains:
        a,b=anchors[seq[0]],anchors[seq[-1]];c0,c1=octilinear_corners(a,b)
        # Endpoint-symmetric information; canonical chain order is preserved across permutations.
        logit=(heads['corner'][seq[0]]+heads['corner'][seq[-1]])/2
        prob=logit.sigmoid();choice=(prob>=.5).to(prob.dtype);st=choice+(prob-prob.detach())
        corner=c0*(1-st)+c1*st
        idx=torch.tensor(seq,device=q.device);gaps=(1+.2*torch.tanh((heads['gap'][idx[:-1]]+heads['gap'][idx[1:]])/2)).double()
        points,distance,knot,total=place_chain(a,b,corner,gaps);q=q.index_copy(0,idx,points)
        if teacher is not None:
            target=g.target.to(q.device).double()[idx];t0,t1=octilinear_corners(target[0],target[-1]);ones=torch.ones_like(gaps)
            p0=place_chain(target[0],target[-1],t0,ones)[0];p1=place_chain(target[0],target[-1],t1,ones)[0]
            err0=(p0-target).square().mean();err1=(p1-target).square().mean()
            if abs(float(err0-err1))>1e-5:corner_losses.append(F.binary_cross_entropy_with_logits(logit,(err1<err0).float()))
        for j,(u,v) in enumerate(zip(seq,seq[1:])):
            # Keep real corner geometry between stations; never render a shortcut chord.
            path=[points[j]]
            if float(distance[j].detach())<float(knot.detach())<float(distance[j+1].detach()):path.append(corner)
            path.append(points[j+1]);key=tuple(sorted((u,v)))
            assert key not in edge_paths,'Physical edge routed twice'
            edge_paths[key]=torch.stack(path if u<v else path[::-1])
    assert set(edge_paths)=={tuple(sorted(e)) for e in g.edges.tolist()}
    center=(q.amax(0)+q.amin(0))/2;scale=(q.amax(0)-q.amin(0)).amax().clamp_min(.01)
    q=(q-center)/scale*1.7
    edge_paths={key:(path-center)/scale*1.7 for key,path in edge_paths.items()}
    return dict(positions=q,edge_paths=edge_paths,chains=chains,
                corner_supervision=torch.stack(corner_losses).mean() if corner_losses else q.sum()*0)

def pieces(layout,g):
    starts=[];ends=[];owners=[]
    for i,(u,v) in enumerate(g.edges.tolist()):
        path=layout['edge_paths'][tuple(sorted((u,v)))]
        for a,b in zip(path,path[1:]):starts.append(a);ends.append(b);owners.append(i)
    return torch.stack(starts),torch.stack(ends),torch.tensor(owners,device=starts[0].device)

def physical_pair_mask(g,owners):
    e=g.edges.to(owners.device)[owners]
    return (e[:,None,:]!=e[None,:,0,None]).all(-1)&(e[:,None,:]!=e[None,:,1,None]).all(-1)

def structured_cost(layout,g,heads,spacing=None):
    q=layout['positions'];parts=straight_losses(q,g,free_layout=True)
    a,b,owner=pieces(layout,g);independent=physical_pair_mask(g,owner);gap=.08/math.sqrt(len(q))
    penetration=separation_penalty(a[:,None],b[:,None],a[None],b[None],gap).masked_fill(~independent,0)
    parts['edge_clearance']=penetration.amax(-1).mean()
    # Clearance for all actual path pieces, including corners absent from station chords.
    edges=g.edges.to(q.device)[owner];mask=(torch.arange(len(q),device=q.device)[:,None]!=edges[None,:,0])&(torch.arange(len(q),device=q.device)[:,None]!=edges[None,:,1])
    ds=point_segment_distance(q[:,None],a[None],b[None])
    parts['station_edge_clearance']=(F.relu(1-ds/gap).square()*mask).amax(-1).mean()
    lengths=norm(b-a);parts['path_detour']=(lengths.sum()/norm(q[g.edges[:,1]]-q[g.edges[:,0]]).sum().clamp_min(.01)-1).clamp_min(0)
    chords=torch.stack([q[seq[-1]]-q[seq[0]] for seq in layout['chains']]);dx,dy=chords.unbind(-1)
    parts['corridor_alignment']=(4*dx*dy*(dx.square()-dy.square())/(chords.square().sum(-1).square()+1e-10)).square().mean()
    # Exact path angles can hide many tiny stair-step bends. Penalize complete
    # drawn routes, including corners between stations, not only station chords.
    turning=[];reversals=[]
    for seq,loop in zip(g.routes,g.loops):
        if loop and seq[-1]!=seq[0]:seq=seq+[seq[0]]
        route=[]
        for u,v in zip(seq,seq[1:]):
            path=layout['edge_paths'][tuple(sorted((u,v)))];path=path if u<v else path.flip(0)
            route.extend(path[:-1].unbind(0))
        route.append(q[seq[-1]])
        path=torch.stack(route);vectors=path[1:]-path[:-1];unit=vectors/norm(vectors)[:,None]
        if len(unit)>1:
            cos=(unit[1:]*unit[:-1]).sum(-1).clamp(-1,1);signed=cross(unit[:-1],unit[1:])
            turning.append((1-cos).sum()/max(1,len(seq)-2))
            reversals.append((signed.abs().sum()-signed.sum().abs())/max(1,len(seq)-2))
    parts['drawn_turning']=torch.stack(turning).mean() if turning else q.sum()*0
    parts['drawn_reversals']=torch.stack(reversals).mean() if reversals else q.sum()*0
    # Angle is exact in the rendered paths. Station-chord angles are not path angles.
    weights=dict(WEIGHTS,angle=0.,geographic_direction=0.,geographic_stress=0.,frame=0.,spacing=.05)
    parts['anchor_budget']=heads['turn'].sigmoid().mean()
    parts['gap_variation']=heads['gap'].tanh().square().mean()
    loss=sum(v*weights.get(k,0) for k,v in parts.items())+.25*parts['corridor_alignment']+.1*parts['drawn_turning']+.05*parts['drawn_reversals']+.08*parts['path_detour']+.03*parts['anchor_budget']+.01*parts['gap_variation']
    if spacing is not None:
        extra,spacing_parts=spacing_terms(arc_intervals(layout,g,(a,b,owner)),g,topology(g)['chains'],spacing)
        parts.update(spacing_parts);parts['base_cost']=loss;parts['map_spacing_cost']=extra;loss=loss+extra
    return loss,parts

@torch.no_grad()
def audit(layout,g,spacing=None):
    q=layout['positions'];result=station_audit(q,g);a,b,owner=pieces(layout,g);independent=physical_pair_mask(g,owner)
    actual=proper_crossings(a[:,None],b[:,None],a[None],b[None])&independent
    theta=torch.atan2((b-a)[:,1],(b-a)[:,0]);err=((theta+math.pi/8)%(math.pi/4)-math.pi/8).abs()*180/math.pi
    original=g.geo.to(q.device);e=g.edges.to(q.device);ga,gb=original[e[owner,0]],original[e[owner,1]]
    old=proper_crossings(ga[:,None],gb[:,None],ga[None],gb[None])
    # Count original physical edge pairs, not multiply a pair by its subdivisions.
    def count(mask):
        pairs=mask.triu(1).nonzero();return len({tuple(sorted((int(owner[i]),int(owner[j])))) for i,j in pairs})
    lengths=torch.linalg.vector_norm(b-a,dim=-1)
    meaningful=lengths>1e-8
    meaningful_max=float(err[meaningful].max()) if meaningful.any() else 0.
    finite=bool(torch.isfinite(q).all() and torch.isfinite(a).all() and torch.isfinite(b).all())
    endpoints=all(torch.allclose(path[0],q[u],atol=1e-9,rtol=0) and torch.allclose(path[-1],q[v],atol=1e-9,rtol=0) for (u,v),path in layout['edge_paths'].items())
    result.update(station_chord_crossings=result['crossings'],crossings=count(actual),introduced_crossings=count(actual&~old),
       path_angle_degrees=float(err.mean()),max_path_angle_degrees=float(err.max()),path_pieces=len(a),
       meaningful_max_path_angle_degrees=meaningful_max,near_zero_path_pieces=int((~meaningful).sum()),
       finite_geometry=finite,endpoints_preserved=endpoints,angle_quality_pass=finite and meaningful_max<.05,
       stations_preserved=len(q)==len(g.ids),edges_preserved=set(layout['edge_paths'])=={tuple(sorted(e)) for e in g.edges.tolist()},
       internal_corners=sum(len(p)-2 for p in layout['edge_paths'].values()),corridors=len(layout['chains']))
    result.update(spacing_audit(arc_intervals(layout,g,(a,b,owner)),g,spacing))
    return result
