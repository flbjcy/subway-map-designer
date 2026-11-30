"""Route-scale straightening with a fixed graph and no interstation bends.

No target coordinates enter the design objective or input features. Constraints
are soft; metrics report failures rather than claiming a planar/exact-angle map.
"""
import math
import torch
from torch import nn
from .model import EncoderBlock
from .losses import norm,cross,route_triples,proper_crossings
from .principles import design_losses,crossing_count

WEIGHTS=dict(angle=.6,turning=.4,detour=.08,station_clearance=1.,edge_clearance=.4,
    station_edge_clearance=.7,collision=1.,geographic_direction=.3,frame=.4,
    ring_area=.6,minimum_edge=.8,spacing=.08,section=.55,reversals=.2,
    extent=.4,geographic_stress=.15,junction_order=.2,incident_overlap=.4,
    cycle_area=.4)
STRAIGHTNESS={'angle','turning','detour','section','reversals'}

class StraightRefiner(nn.Module):
    """Joint station correction; one coordinate per station shared by all routes."""
    def __init__(self,width=256,layers=4,heads=8):
        super().__init__();self.embed=nn.Linear(15,width)
        self.blocks=nn.ModuleList([EncoderBlock(width,heads,0.,stable=True) for _ in range(layers)])
        self.offset=nn.Linear(width,2);nn.init.zeros_(self.offset.weight);nn.init.zeros_(self.offset.bias)
    def forward(self,p,batch,g):
        h=self.embed(torch.cat([p,batch['geo'],batch['features'],batch['rich_features']],-1))
        for block in self.blocks:h=block(h,batch)
        return (p+.2*self.offset(h).tanh())[0,:len(g.ids)]

def route_windows(g,width,free_layout=False):
    result=set()
    for seq,loop in zip(g.routes,g.loops):
        seq=seq[:-1] if seq[0]==seq[-1] else seq
        if len(seq)<width:continue
        if free_layout and loop and width>3 and width>len(seq)//2:continue
        ext=seq+seq[:width-1] if loop else seq
        for i in range(len(seq) if loop else len(seq)-width+1):
            w=tuple(ext[i:i+width])
            if len(set(w))==width:result.add(min(w,w[::-1]))
    return sorted(result)

def topology_features(g,free_layout=False):
    """Cache geography-only windows and fundamental cycles, never schematic targets."""
    cache_name='_straight_free_topology' if free_layout else '_straight_topology'
    if hasattr(g,cache_name):return getattr(g,cache_name)
    windows={}
    for width in (3,5,9,17):
        candidates=route_windows(g,width,free_layout)
        # Long sections only where geographic routes are reasonably direct.
        # Local triples always get soft straightening; loops retain area below.
        if width>3 and not free_layout:
            candidates=[w for w in candidates if float(norm(g.geo[w[-1]]-g.geo[w[0]])/norm(g.geo[list(w)][1:]-g.geo[list(w)][:-1]).sum())>.85]
        windows[width]=candidates
    n=len(g.ids);adj=[set() for _ in range(n)]
    for a,b in g.edges.tolist():adj[a].add(b);adj[b].add(a)
    parent={};depth={};tree=set()
    for root in sorted(range(n),key=lambda i:g.ids[i]):
        if root in parent:continue
        parent[root]=root;depth[root]=0;queue=[root]
        for a in queue:
            for b in sorted(adj[a],key=lambda i:g.ids[i]):
                if b not in parent:parent[b]=a;depth[b]=depth[a]+1;tree.add(tuple(sorted((a,b))));queue.append(b)
    cycles=[]
    for a,b in g.edges.tolist():
        if tuple(sorted((a,b))) in tree:continue
        left=[a];right=[b]
        while left[-1]!=right[-1]:
            if depth[left[-1]]>=depth[right[-1]]:left.append(parent[left[-1]])
            else:right.append(parent[right[-1]])
        seq=left+right[-2::-1]
        if len(seq)>=3:cycles.append(seq)
    junctions=[];incident=[]
    for mid,neighbours in enumerate(adj):
        neighbours=sorted(neighbours)
        for i,a in enumerate(neighbours):
            for b in neighbours[i+1:]:
                incident.append((a,mid,b))
                if len(neighbours)>=3:
                    u,v=g.geo[a]-g.geo[mid],g.geo[b]-g.geo[mid]
                    sine=cross(u,v)/(norm(u)*norm(v))
                    if abs(float(sine))>.35:junctions.append((a,mid,b,float(sine.sign())))
    result=dict(windows=windows,cycles=cycles,junctions=junctions,incident=incident)
    setattr(g,cache_name,result);return result

def straight_losses(p,g,free_layout=False):
    parts=design_losses(p,g);geo=g.geo.to(p.device);topo=topology_features(g,free_layout);zero=p.sum()*0
    section=[];reversals=[]
    for width,windows in topo['windows'].items():
        if not windows:continue
        idx=torch.tensor(windows,device=p.device);q=p[idx];v=q[:,1:]-q[:,:-1]
        length=norm(v).sum(-1);chord=q[:,-1]-q[:,0];unit=chord/norm(chord)[:,None]
        # Off-chord deviation and arc excess cannot cancel for an S-shaped route.
        lateral=cross(q[:,1:-1]-q[:,:1],unit[:,None]).abs().mean(-1)
        section.append((lateral/length.clamp_min(.03)+(length-norm(chord)).clamp_min(0)/length.clamp_min(.03)).mean())
        unit_v=v/norm(v)[...,None];signed=cross(unit_v[:,:-1],unit_v[:,1:])
        if signed.shape[1]>1:
            # Ordered route windows, unlike independently canonicalized triples.
            reversal=(signed.abs().sum(-1)-signed.sum(-1).abs())/signed.shape[1]
            reversals.append(reversal.mean())
    parts['section']=torch.stack(section).mean() if section else zero
    parts['reversals']=torch.stack(reversals).mean() if reversals else zero
    # Preserve broad two-dimensional extent while allowing substantial schematic distortion.
    pc=p-p.mean(0);gc=geo-geo.mean(0);cov=pc.T@pc/len(p);gcov=gc.T@gc/len(p)
    # Trace and determinant avoid eigendecomposition's undefined gradients at repeated eigenvalues.
    scale=gcov.trace().clamp_min(.01);tr=cov.trace()/scale
    det=cov.det();gdet=gcov.det().clamp_min(0)
    parts['extent']=torch.relu(.5-tr).square()+torch.relu(tr-2.).square()+torch.relu(.2*gdet-det).square()/(gdet.square()+1e-6)
    dp=norm(p[:,None]-p[None]);dg=norm(geo[:,None]-geo[None]);far=dg>.3
    ratio=dp/dg.clamp_min(.1)
    stress=torch.relu(.4-ratio).square()+torch.relu(ratio-2.5).square()
    parts['geographic_stress']=stress[far].mean() if far.any() else zero
    if topo['junctions']:
        t=torch.tensor(topo['junctions'],device=p.device);idx=t[:,:3].long()
        u,v=p[idx[:,0]]-p[idx[:,1]],p[idx[:,2]]-p[idx[:,1]]
        sine=cross(u,v)/(norm(u)*norm(v))
        parts['junction_order']=torch.relu(.1-sine*t[:,3]).square().mean()
    else:parts['junction_order']=zero
    if topo['incident']:
        idx=torch.tensor(topo['incident'],device=p.device);u,v=p[idx[:,0]]-p[idx[:,1]],p[idx[:,2]]-p[idx[:,1]]
        gu,gv=geo[idx[:,0]]-geo[idx[:,1]],geo[idx[:,2]]-geo[idx[:,1]]
        cos=(u*v).sum(-1)/(norm(u)*norm(v));gcos=(gu*gv).sum(-1)/(norm(gu)*norm(gv))
        # Never force apart already co-directional geographic track bundles.
        active=gcos<.95
        parts['incident_overlap']=torch.relu(cos[active]-.95).square().mean()*100 if active.any() else zero
    else:parts['incident_overlap']=zero
    area=[]
    for seq in topo['cycles']:
        ref=cross(geo[seq],geo[seq].roll(-1,0)).sum()/2
        if abs(float(ref))<.005:continue
        actual=cross(p[seq],p[seq].roll(-1,0)).sum()/2
        area.append((torch.relu(.2*ref.abs()-actual*ref.sign())/ref.abs().clamp_min(.01)).square())
    parts['cycle_area']=torch.stack(area).mean() if area else zero
    return parts

def straight_cost(p,g,straightness_scale=1.,free_layout=False):
    parts=straight_losses(p,g,free_layout)
    weights=dict(WEIGHTS,geographic_direction=0.,geographic_stress=0.) if free_layout else WEIGHTS
    return sum(v*weights.get(k,0)*(straightness_scale if k in STRAIGHTNESS else 1.) for k,v in parts.items()),parts

@torch.no_grad()
def audit(p,g):
    e=g.edges.to(p.device);v=p[e[:,1]]-p[e[:,0]];length=norm(v)
    theta=torch.atan2(v[:,1],v[:,0]);err=((theta+math.pi/8)%(math.pi/4)-math.pi/8).abs()*180/math.pi
    triples=route_triples(g.routes,g.loops);turn=p.new_zeros(1)
    if triples:
        t=torch.tensor(triples,device=p.device);u,w=p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,1]]
        turn=torch.acos(((u*w).sum(-1)/(norm(u)*norm(w))).clamp(-1,1))*180/math.pi
    a,b=p[e[:,0]],p[e[:,1]];ga,gb=g.geo.to(p.device)[e[:,0]],g.geo.to(p.device)[e[:,1]]
    independent=(e[:,None,:]!=e[None,:,0,None]).all(-1)&(e[:,None,:]!=e[None,:,1,None]).all(-1)
    actual=proper_crossings(a[:,None],b[:,None],a[None],b[None]);original=proper_crossings(ga[:,None],gb[:,None],ga[None],gb[None])
    d=norm(p[:,None]-p[None]);close=(d<.06/math.sqrt(len(p))).triu(1)
    loop_failures=0
    for seq in topology_features(g)['cycles']:
        ref=cross(g.geo[seq],g.geo[seq].roll(-1,0)).sum()/2
        if abs(float(ref))<.005:continue
        area=cross(p[seq],p[seq].roll(-1,0)).sum()/2
        loop_failures+=int(float(area)*float(ref.sign())<.2*abs(float(ref)))
    return dict(loop_area_failures=loop_failures,out_of_frame_stations=int((p.abs().amax(-1)>1.15).sum()),crossings=int((actual&independent).triu(1).sum()),introduced_crossings=int((actual&~original&independent).triu(1).sum()),
        angle_degrees=float(err.mean()),mean_turn_degrees=float(turn.mean()),bend_fraction=float((turn>10).float().mean()),
        collapsed_station_pairs=int(close.sum()),short_edge_fraction=float((length<.06/math.sqrt(len(p))).float().mean()),
        station_count=len(p),edge_count=len(e),max_coordinate=float(p.abs().max()))

def selection(report,baseline):
    """No new crossing/collapse regressions hidden by averaging easy networks."""
    refs={(r['city'],r['seed']):r for r in baseline['samples']};excess=[];collapse=[];relative=[];turn=[];other_failures=[]
    for row in report['samples']:
        b=refs[(row['city'],row['seed'])]
        excess.append(max(0,row['introduced_crossings']-b['introduced_crossings']))
        collapse.append(max(0,row['collapsed_station_pairs']-b['collapsed_station_pairs']))
        other_failures.append(sum(max(0,row.get(k,0)-b.get(k,0)) for k in ('loop_area_failures','out_of_frame_stations')))
        relative.append(row['cost']/max(b['cost'],.01));turn.append(row['mean_turn_degrees']/max(b['mean_turn_degrees'],1.))
    return (max(excess),sum(excess),sum(collapse),sum(other_failures),sum(r['introduced_crossings'] for r in report['samples']),
            max(relative),sum(relative)/len(relative),sum(turn)/len(turn))
