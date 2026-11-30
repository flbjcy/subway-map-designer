"""Small local/context graph network and checked within-network preferences."""
import torch
from torch import nn
from .principles import layout_features,design_cost

class LayoutQuality(nn.Module):
    def __init__(self,width=64):
        super().__init__();self.embed=nn.Sequential(nn.Linear(10,width),nn.SiLU())
        self.layers=nn.ModuleList([nn.Sequential(nn.Linear(width*3,width),nn.SiLU(),nn.Linear(width,width)) for _ in range(2)])
        self.head=nn.Sequential(nn.Linear(width*2,64),nn.SiLU(),nn.Linear(64,1))
    def forward(self,p,g):
        return self.score_features(*layout_features(p,g))
    def score_features(self,f,a,near):
        h=self.embed(f)
        for layer in self.layers:h=h+.1*layer(torch.cat([h,a@h,near@h],-1))
        # Bounded scores limit the incentive to exploit arbitrarily large rewards.
        return 3*self.head(torch.cat([h.mean(0),h.amax(0)],-1)).squeeze().tanh()

def corrupt(p,kind,generator):
    q=p.clone();n=len(p)
    if kind=='jitter':q=q+.08*torch.randn(p.shape,device=p.device,generator=generator)
    elif kind=='crowd':
        i=int(torch.randint(n,(),generator=generator,device=p.device));idx=(p-p[i]).square().sum(-1).argsort()[:max(3,n//5)]
        q[idx]=p[idx].mean(0)+.1*(p[idx]-p[idx].mean(0))
    elif kind=='twist':
        theta=.8*torch.sin(p[:,0]*5);c,s=theta.cos(),theta.sin();q=torch.stack([c*p[:,0]-s*p[:,1],s*p[:,0]+c*p[:,1]],-1)
    elif kind=='swap':
        idx=torch.randperm(n,device=p.device,generator=generator)[:2];q[idx]=q[idx.flip(0)]
    else:raise ValueError(kind)
    return q

@torch.no_grad()
def preference_pairs(graphs,device='cpu',seed=0,repeats=1,kinds=('jitter','crowd','twist','swap')):
    rng=torch.Generator(device=device).manual_seed(seed);pairs=[]
    for g in graphs:
        good=g.target.to(device);base=float(design_cost(good,g))
        for kind in kinds:
            for _ in range(repeats):
                bad=corrupt(good,kind,rng);cost=float(design_cost(bad,g))
                # A synthetic perturbation is not automatically a valid negative.
                if cost>base+.02:pairs.append((g,good,bad,kind,cost-base))
    return pairs
