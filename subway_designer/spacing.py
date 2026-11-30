"""Soft map-wide spacing measured along rendered paths between real stations."""
import math
import torch
import torch.nn.functional as F
from .losses import route_triples

DEFAULTS=dict(lower=.65,upper=1.6,edge_weight=1.,corridor_weight=.35,local_weight=.1)

def arc_intervals(layout,g,segments=None):
    """One arc length per physical edge; shared route membership never duplicates it."""
    if segments is None:
        starts=[];ends=[];owners=[]
        for i,e in enumerate(g.edges.tolist()):
            p=layout['edge_paths'][tuple(sorted(e))]
            starts.append(p[:-1]);ends.append(p[1:]);owners.extend([i]*(len(p)-1))
        a,b=torch.cat(starts),torch.cat(ends)
        owner=torch.tensor(owners,device=a.device)
    else:a,b,owner=segments
    piece_lengths=torch.linalg.vector_norm(b-a,dim=-1)
    return piece_lengths.new_zeros(len(g.edges)).index_add(0,owner,piece_lengths)

def reference_scale(lengths,n):
    # A robust, detached moving target prevents a few outliers from dictating scale.
    # Do not floor this at a typical station distance: that would reward shrinking
    # long intervals once the median crossed the floor. Absolute clearance,
    # minimum-edge and extent safeguards remain in the unchanged base objective.
    return lengths.detach().median().clamp_min(1e-12)

def band_penalty(ratio,cfg):
    short=F.relu(cfg['lower']-ratio).square()
    excess=F.relu(ratio-cfg['upper'])
    long=F.huber_loss(excess,torch.zeros_like(excess),delta=1.,reduction='none')
    return short+long

def spacing_terms(lengths,g,coarse_chains,config):
    cfg=dict(DEFAULTS,**config);scale=reference_scale(lengths,len(g.ids))
    lookup={tuple(sorted(e)):i for i,e in enumerate(g.edges.tolist())}
    parts={'map_interval_band':band_penalty(lengths/scale,cfg).mean()}
    budgets=[];weights=[]
    for seq in coarse_chains:
        idx=torch.tensor([lookup[tuple(sorted(e))] for e in zip(seq,seq[1:])],device=lengths.device)
        # Fixed topological corridors, not learned turn-anchor splits. Adding turns
        # cannot create extra budgets or hide a long branch.
        budgets.append(band_penalty(lengths[idx].sum()/(len(idx)*scale),cfg))
        weights.append(math.sqrt(len(idx)))
    w=lengths.new_tensor(weights)
    parts['map_corridor_budget']=(torch.stack(budgets)*w).sum()/w.sum()
    triples=route_triples(g.routes,g.loops)
    if triples:
        left=torch.tensor([lookup[tuple(sorted((a,b)))] for a,b,c in triples],device=lengths.device)
        right=torch.tensor([lookup[tuple(sorted((b,c)))] for a,b,c in triples],device=lengths.device)
        parts['map_local_spacing']=((lengths[left]-lengths[right])/(lengths[left]+lengths[right]).clamp_min(.12/math.sqrt(len(g.ids)))).square().mean()
    else:parts['map_local_spacing']=lengths.sum()*0
    cost=cfg['edge_weight']*parts['map_interval_band']+cfg['corridor_weight']*parts['map_corridor_budget']+cfg['local_weight']*parts['map_local_spacing']
    return cost,parts

@torch.no_grad()
def spacing_audit(lengths,g,config=None):
    cfg=dict(DEFAULTS,**(config or {}));median=lengths.median();scale=reference_scale(lengths,len(g.ids))
    ratio=lengths/scale;lookup={tuple(sorted(e)):i for i,e in enumerate(g.edges.tolist())}
    routes=[]
    for i,(seq,loop) in enumerate(zip(g.routes,g.loops)):
        pairs=list(zip(seq,seq[1:]))
        if loop and seq[0]!=seq[-1]:pairs.append((seq[-1],seq[0]))
        ids=sorted({lookup[tuple(sorted(e))] for e in pairs})
        v=lengths[ids]
        routes.append(dict(route_index=i,intervals=len(ids),median=float(v.median()),mean_ratio=float(v.mean()/scale),maximum_ratio=float(v.max()/scale)))
    quantiles=torch.quantile(lengths,lengths.new_tensor([.1,.9]))
    return dict(path_spacing_median=float(median),path_spacing_reference=float(scale),path_spacing_p10=float(quantiles[0]),path_spacing_p90=float(quantiles[1]),path_spacing_maximum=float(lengths.max()),path_spacing_p90_ratio=float(quantiles[1]/scale),path_spacing_maximum_ratio=float(ratio.max()),path_spacing_short_fraction=float((ratio<cfg['lower']).double().mean()),path_spacing_long_fraction=float((ratio>cfg['upper']).double().mean()),path_spacing_routes=routes)
