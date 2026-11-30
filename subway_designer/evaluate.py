"""Reference fidelity plus readability; neither alone establishes a good map."""
import torch
from .losses import geometric_losses,proper_crossings,norm

@torch.no_grad()
def metrics(p,g):
    target=g.target.to(p.device)
    result={k:float(v) for k,v in geometric_losses(p,g).items()}
    result['coordinate_rmse']=float((p-target).square().mean().sqrt())
    e=g.edges.to(p.device);a,b=p[e[:,0]],p[e[:,1]]
    mask=(e[:,None,:]!=e[None,:,0,None]).all(-1)&(e[:,None,:]!=e[None,:,1,None]).all(-1)
    crossing=proper_crossings(a[:,None],b[:,None],a[None],b[None])
    result['nonincident_crossings']=int((crossing&mask).triu(1).sum())
    reference=proper_crossings(target[e[:,0]][:,None],target[e[:,1]][:,None],target[e[:,0]][None],target[e[:,1]][None])
    result['introduced_crossings']=int((crossing&mask&~reference).triu(1).sum())
    v=b-a
    theta=torch.atan2(v[:,1],v[:,0])
    error=(theta+torch.pi/8).remainder(torch.pi/4)-torch.pi/8
    result['mean_angle_error_degrees']=float(error.abs().mean()*180/torch.pi)
    d=norm(p[:,None]-p[None,:]);d.fill_diagonal_(float('inf'))
    result['minimum_station_distance']=float(d.min())
    displacement=p-g.geo.to(p.device)
    result['station_specific_displacement_rms']=float((displacement-displacement.mean(0)).square().mean().sqrt())
    result['station_count']=len(g.ids)
    result['edge_count']=len(g.edges)
    return result
