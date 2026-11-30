"""Soft geometric preferences on estimated CLEAN coordinates, not on noise.

These penalties do not guarantee crossing-free geometry. Shared physical edges
occur once; endpoint-sharing pairs are excluded from edge separation. Reference
crossings are not penalized as newly introduced crossings. Rings retain signed area.
"""
import math
import torch
import torch.nn.functional as F

DEFAULT_WEIGHTS = dict(angle=.03, turning=.02, detour=.03, station_clearance=.15,
    edge_clearance=.05, station_edge_clearance=.05, crossing=.05,
    geographic_direction=.03, frame=.10, ring_area=.10)

def norm(x):
    return (x.square().sum(-1) + 1e-10).sqrt()

def cross(a, b):
    return a[..., 0]*b[..., 1] - a[..., 1]*b[..., 0]

def point_segment_distance(p, a, b):
    v = b-a
    t = ((p-a)*v).sum(-1) / v.square().sum(-1).clamp_min(1e-10)
    closest = a + t.clamp(0, 1)[..., None]*v
    return norm(p-closest)

def proper_crossings(a, b, c, d):
    return ((cross(b-a, c-a)*cross(b-a, d-a) < -1e-10)
            & (cross(d-c, a-c)*cross(d-c, b-c) < -1e-10))

def separation_penalty(a, b, c, d, gap):
    """Linear penetration/clearance hinge on separating axes of both segments.

    Unlike a sigmoid crossing probability, this retains gradients for deep
    intersections. Tangents also distinguish disjoint collinear segments.
    Zero-length segments are handled by the station/edge supervision terms.
    """
    u, v = b-a, d-c
    u, v = u/norm(u)[..., None], v/norm(v)[..., None]
    axes = (u, v, torch.stack([-u[..., 1], u[..., 0]], -1),
            torch.stack([-v[..., 1], v[..., 0]], -1))
    penetration = []
    for axis in axes:
        pa, pb, pc, pd = [(q*axis).sum(-1) for q in (a,b,c,d)]
        penetration.extend((torch.maximum(pa,pb)-torch.minimum(pc,pd),
                            torch.maximum(pc,pd)-torch.minimum(pa,pb)))
    return F.relu(1 + torch.stack(penetration).amin(0)/gap)

def edge_vector_loss(p, target, edges):
    """City-normalized relative-position supervision, including edge direction."""
    target = target.to(p.device); edges = edges.to(p.device)
    reference = target[edges[:,1]]-target[edges[:,0]]
    predicted = p[edges[:,1]]-p[edges[:,0]]
    scale = reference.square().sum(-1).mean().sqrt().clamp_min(.05)
    return F.smooth_l1_loss(predicted/scale, reference/scale)

def octilinear_loss(p, edges):
    v = p[edges[:, 1]] - p[edges[:, 0]]
    dx, dy = v.unbind(-1)
    # sin(4 theta)^2, without atan2's singular derivative at (0,0).
    sin4 = 4*dx*dy*(dx.square()-dy.square()) / (v.square().sum(-1).square()+1e-10)
    return sin4.square().mean()

def route_triples(routes, loops):
    out = set()
    for seq, loop in zip(routes, loops):
        seq = seq[:-1] if len(seq)>1 and seq[0]==seq[-1] else seq
        ext = seq + seq[:2] if loop else seq
        for a,b,c in zip(ext,ext[1:],ext[2:]):
            if len({a,b,c}) == 3:
                # Reversed traversal has the same turning cost; avoid duplicate branch weighting.
                out.add(min((a,b,c),(c,b,a)))
    return sorted(out)

def turning_loss(p, triples):
    if not triples:
        return p.sum()*0
    t = torch.as_tensor(triples, device=p.device)
    u, v = p[t[:,1]]-p[t[:,0]], p[t[:,2]]-p[t[:,1]]
    cosine = (u*v).sum(-1)/(norm(u)*norm(v))
    # Approximately absolute turn for small angles; opposing turns cannot cancel.
    return ((1-cosine).clamp_min(0)+1e-4).sqrt().mean() - .01

def detour_loss(p, routes, loops):
    windows = set()
    for seq, loop in zip(routes, loops):
        if loop:  # Do not optimize a ring into an open straight route.
            continue
        width = min(4,len(seq))
        if width < 3:
            continue
        for i in range(len(seq)-width+1):
            w = tuple(seq[i:i+width])
            if len(set(w)) == len(w):
                windows.add(min(w,w[::-1]))
    if not windows:
        return p.sum()*0
    values=[]
    for w in windows:
        q=p[list(w)]
        length=norm(q[1:]-q[:-1]).sum()
        chord=norm(q[-1]-q[0])
        values.append((length-chord).clamp_min(0)/(length.detach().clamp_min(.05)))
    return torch.stack(values).mean()

def ring_area_loss(p, target, routes, loops):
    values=[]
    for seq, loop in zip(routes, loops):
        if not loop:
            continue
        seq=seq[:-1] if seq[0]==seq[-1] else seq
        if len(seq)<3:
            continue
        def area(x):
            q=x[seq]
            return cross(q,torch.roll(q,-1,0)).sum()/2
        ref=area(target)
        if ref.abs().item() < 1e-5:
            continue
        desired=.25*ref.abs()
        values.append((F.relu(desired-area(p)*ref.sign())/desired.clamp_min(.01)).square())
    return torch.stack(values).mean() if values else p.sum()*0

def geometric_losses(p, graph):
    n=len(graph.ids)
    assert p.shape==(n,2)
    edges=graph.edges.to(p.device)
    geo,target=graph.geo.to(p.device),graph.target.to(p.device)
    gap=.35/math.sqrt(n)
    distances=norm(p[:,None]-p[None,:])
    station=(F.relu(1-distances/gap).square()*~torch.eye(n,device=p.device,dtype=torch.bool)).amax(-1).mean()
    a,b=p[edges[:,0]],p[edges[:,1]]
    e=len(edges)
    independent=(edges[:,None,:]!=edges[None,:,0,None]).all(-1)&(edges[:,None,:]!=edges[None,:,1,None]).all(-1)
    # Evaluate independent edge pairs in chunks, keeping geometry memory bounded.
    clear_total=p.sum()*0;cross_total=p.sum()*0;collision_total=p.sum()*0;pair_count=0
    ra,rb=target[edges[:,0]],target[edges[:,1]]
    for start in range(0,e,128):
        end=min(e,start+128)
        aa,bb,cc,dd=a[start:end,None],b[start:end,None],a[None],b[None]
        mask=independent[start:end]
        dist=torch.stack([point_segment_distance(aa,cc,dd),point_segment_distance(bb,cc,dd),
                          point_segment_distance(cc,aa,bb),point_segment_distance(dd,aa,bb)]).amin(0)
        clear=F.relu(1-dist/(gap*.65)).square()*mask
        clear_total=clear_total+clear.amax(-1).sum()
        d1=cross(bb-aa,cc-aa)/norm(bb-aa);d2=cross(bb-aa,dd-aa)/norm(bb-aa)
        d3=cross(dd-cc,aa-cc)/norm(dd-cc);d4=cross(dd-cc,bb-cc)/norm(dd-cc)
        soft=torch.sigmoid(-d1*d2/(gap*gap))*torch.sigmoid(-d3*d4/(gap*gap))
        # Orientation products alone also flag distant collinear segments. Require
        # a soft overlap of their bounding boxes so straight separated edges are free.
        overlap=torch.minimum(torch.maximum(aa,bb),torch.maximum(cc,dd))-torch.maximum(torch.minimum(aa,bb),torch.minimum(cc,dd))
        soft=soft*torch.sigmoid(overlap/(gap*.1)).prod(-1)
        allowed=proper_crossings(ra[start:end,None],rb[start:end,None],ra[None],rb[None])
        active=mask&~allowed
        # Worst conflict per edge, not an average diluted by O(E^2) harmless pairs.
        collision=separation_penalty(aa,bb,cc,dd,gap*.65)*active
        collision_total=collision_total+collision.amax(-1).sum()
        cross_total=cross_total+(soft*active).sum()
        pair_count+=int(active.sum())
    edgeclear=clear_total/max(1,e)
    crossing=cross_total/max(1,pair_count)
    # All nonincident station-to-edge pairs, including stations on an unrelated route.
    station_edge=[]
    for start in range(0,n,128):
        idx=torch.arange(start,min(n,start+128),device=p.device)
        dist=point_segment_distance(p[idx,None],a[None],b[None])
        mask=(idx[:,None]!=edges[None,:,0])&(idx[:,None]!=edges[None,:,1])
        station_edge.append((F.relu(1-dist/(gap*.65)).square()*mask).amax(-1))
    station_edge=torch.cat(station_edge).mean()
    u,v=p[edges[:,1]]-p[edges[:,0]],geo[edges[:,1]]-geo[edges[:,0]]
    direction=F.relu(-(u*v).sum(-1)/(norm(u)*norm(v))).square().mean()
    box_center=(p.amax(0)+p.amin(0))/2
    span=(p.amax(0)-p.amin(0)).max()
    frame=F.relu(p.abs()-1.).square().mean()+box_center.square().mean()+F.relu(1.2-span).square()
    return dict(angle=octilinear_loss(p,edges),turning=turning_loss(p,route_triples(graph.routes,graph.loops)),
        detour=detour_loss(p,graph.routes,graph.loops),station_clearance=station,
        edge_clearance=edgeclear,station_edge_clearance=station_edge,crossing=crossing,
        collision=collision_total/max(1,e),
        geographic_direction=direction,frame=frame,
        ring_area=ring_area_loss(p,target,graph.routes,graph.loops))

def weighted_geometry(parts, weights=None):
    weights=DEFAULT_WEIGHTS if weights is None else weights
    return sum(value*weights.get(key,0) for key,value in parts.items())

def noise_loss(prediction, noise, valid):
    # Give each city equal weight rather than weighting cities by their station count.
    error=(prediction-noise).square().sum(-1)*valid
    return (error.sum(-1)/(2*valid.sum(-1))).mean()
