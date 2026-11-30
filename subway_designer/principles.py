"""Reference-independent geometry and differentiable graph design features."""
import math
import torch
from .data import Graph,collate
from .losses import geometric_losses,route_triples,norm,proper_crossings

WEIGHTS=dict(angle=.25,turning=.06,detour=.05,station_clearance=.6,edge_clearance=.3,
    station_edge_clearance=.3,collision=.3,geographic_direction=.1,frame=.2,ring_area=.1,
    minimum_edge=.3,spacing=.04)

def design_losses(p,g):
    # Crossings already present in the geographic embedding are exempt, not every
    # intersection in a human target. This is a documented conservative heuristic.
    proxy=Graph(g.name,g.ids,g.geo,g.geo,g.edges,g.routes,g.loops,g.colors)
    parts=geometric_losses(p,proxy)
    e=g.edges.to(p.device);length=norm(p[e[:,1]]-p[e[:,0]])
    minimum=.12/math.sqrt(len(p))
    parts['minimum_edge']=torch.relu(1-length/minimum).square().mean()
    triples=route_triples(g.routes,g.loops)
    if triples:
        t=torch.tensor(triples,device=p.device);a=norm(p[t[:,1]]-p[t[:,0]]);b=norm(p[t[:,2]]-p[t[:,1]])
        parts['spacing']=((a-b)/(a+b).clamp_min(minimum)).square().mean()
    else:parts['spacing']=p.sum()*0
    return parts

def design_cost(p,g):return sum(v*WEIGHTS.get(k,0) for k,v in design_losses(p,g).items())

def rich_batch(graphs,device='cpu'):
    batch=collate(graphs,device);extra=torch.zeros(*batch['geo'].shape[:2],6,device=device)
    continuation=torch.zeros_like(batch['adjacency'])
    for k,g in enumerate(graphs):
        n=len(g.ids);p=g.geo.to(device);ends=p.new_zeros(n);loops=p.new_zeros(n);counts=p.new_zeros(n,n)
        for route,loop in zip(g.routes,g.loops):
            if loop:loops[list(set(route))]+=1
            else:ends[route[0]]+=1;ends[route[-1]]+=1
            for a,b in zip(route,route[1:]):counts[a,b]+=1;counts[b,a]+=1
        turn=p.new_zeros(n);tn=p.new_zeros(n)
        for a,b,c in route_triples(g.routes,g.loops):
            continuation[k,a,c]=continuation[k,c,a]=1
            u,v=p[b]-p[a],p[c]-p[b];turn[b]+=1-(u*v).sum()/(norm(u)*norm(v));tn[b]+=1
        d=norm(p[:,None]-p[None,:]);mask=~torch.eye(n,dtype=torch.bool,device=device)
        degree=batch['adjacency'][k,:n,:n].sum(-1).clamp_min(1)
        extra[k,:n]=torch.stack([ends.log1p(),loops.log1p(),turn/tn.clamp_min(1),
            (counts>1).sum(-1)/degree,(torch.exp(-d/.15)*mask).sum(-1).log1p(),
            d.masked_fill(~mask,10.).amin(-1)],-1)
    batch.update(rich_features=extra,continuation=continuation)
    return batch

def layout_features(p,g):
    """Local invariants, adjacency and soft proximity; never reads g.target."""
    n=len(p);e=g.edges.to(p.device);adj=p.new_zeros(n,n);adj[e[:,0],e[:,1]]=1;adj[e[:,1],e[:,0]]=1
    degree=adj.sum(-1);den=degree.clamp_min(1)
    # Translation and uniform-scale invariant design encoding.
    q=p-p.mean(0);q=q/q.square().sum(-1).mean().sqrt().clamp_min(.01)
    v=q[None]-q[:,None];d=norm(v);dx,dy=v.unbind(-1)
    angle=(4*dx*dy*(dx.square()-dy.square())/(d.pow(4)+1e-8)).square()
    mean=(d*adj).sum(-1)/den
    var=((d-mean[:,None]).square()*adj).sum(-1)/den
    turn=q.new_zeros(n);tn=q.new_zeros(n);ends=q.new_zeros(n);members=q.new_zeros(n)
    for a,b,c in route_triples(g.routes,g.loops):
        u,v=q[b]-q[a],q[c]-q[b];turn[b]+=1-(u*v).sum()/(norm(u)*norm(v));tn[b]+=1
    for r,loop in zip(g.routes,g.loops):
        members[list(set(r))]+=1
        if not loop:ends[r[0]]+=1;ends[r[-1]]+=1
    eye=torch.eye(n,dtype=torch.bool,device=p.device);unrelated=(adj==0)&~eye
    near=d.masked_fill(~unrelated,10.).amin(-1)
    proximity=torch.exp(-d/.2).masked_fill(eye,0)
    f=torch.stack([degree.log1p(),mean,(var+1e-8).sqrt().clamp_max(4),(angle*adj).sum(-1)/den,
        turn/tn.clamp_min(1),near,(proximity*unrelated).sum(-1).log1p(),ends.log1p(),members.log1p(),(degree>=3).float()],-1)
    return f,adj/den[:,None],proximity/proximity.sum(-1,keepdim=True).clamp_min(1e-6)

def crossing_count(p,g):
    e=g.edges.to(p.device);a,b=p[e[:,0]],p[e[:,1]]
    mask=(e[:,None,:]!=e[None,:,0,None]).all(-1)&(e[:,None,:]!=e[None,:,1,None]).all(-1)
    return int((proper_crossings(a[:,None],b[:,None],a[None],b[None])&mask).triu(1).sum())
