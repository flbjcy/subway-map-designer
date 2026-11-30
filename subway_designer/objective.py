"""Versioned objectives. The legacy epsilon path remains readable for old runs."""
import torch
from .losses import noise_loss, edge_vector_loss, geometric_losses, weighted_geometry, DEFAULT_WEIGHTS


def make_input(diffusion, batch, t, eps):
    if diffusion.prediction_type == 'deterministic':
        return batch['geo'], torch.zeros_like(t)
    return diffusion.add_noise(batch['target'], t, eps), t


def supervised_loss(prediction, target, valid, weights=None):
    per_city = ((prediction-target).square().sum(-1)*valid).sum(-1)/(2*valid.sum(-1))
    if weights is not None:
        per_city = per_city*weights
    return per_city.mean()


def objective(prediction, noisy, eps, t, batch, graphs, diffusion, cfg, step):
    clean = diffusion.clean_estimate(noisy, t, prediction)
    modern = diffusion.prediction_type != 'epsilon'
    if modern:
        # Keep high-noise, condition-dependent examples supervised; bounded weights
        # avoid the 1/alpha instability of converting epsilon error into x0 error.
        weight = .25 + .75*diffusion.alpha_bar[t]
        if diffusion.prediction_type == 'deterministic':
            weight = torch.ones_like(weight)
        primary = supervised_loss(clean, batch['target'], batch['valid'], weight)
        edge = sum(edge_vector_loss(clean[i,:len(g.ids)], g.target, g.edges)
                   * weight[i] for i,g in enumerate(graphs))/len(graphs)
    else:
        primary = noise_loss(prediction, eps, batch['valid'])
        edge = primary*0
    geometry = primary*0
    warmup = cfg.get('geometry_warmup_steps',200)
    ramp = min(1,max(0,(step-warmup)/max(1,warmup)))
    parts_acc = {}
    if ramp>0 and step%cfg.get('geometry_every',1)==0:
        eligible = range(len(graphs)) if modern else (t.float()/diffusion.timesteps <= cfg.get('geometry_max_noise_fraction',.6)).nonzero().flatten().tolist()
        for i in eligible:
            parts=geometric_losses(clean[i,:len(graphs[i].ids)],graphs[i])
            factor = weight[i] if modern else diffusion.alpha_bar[t[i]].square()
            geometry = geometry + factor*weighted_geometry(parts,cfg.get('geometry_weights',DEFAULT_WEIGHTS))/len(graphs)
            for key,value in parts.items():
                parts_acc[key]=parts_acc.get(key,0)+float(value.detach())/len(graphs)
    total = primary + cfg.get('edge_vector_weight',0)*edge + ramp*geometry
    return total, dict(primary=primary, edge_vector=edge, geometry=geometry,
                       geometry_ramp=ramp, geometry_parts=parts_acc)
