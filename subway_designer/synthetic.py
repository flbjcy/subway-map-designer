"""Deterministic diagnostic layouts, never counted as independent real cities."""
import math
import torch
from .data import Graph

def make_graph(name, xy, routes, loops=None, geo=None):
    loops=loops or [False]*len(routes)
    edges=set()
    for r,loop in zip(routes,loops):
        pairs=list(zip(r,r[1:]))
        if loop and r[-1]!=r[0]:pairs.append((r[-1],r[0]))
        edges.update(tuple(sorted(e)) for e in pairs)
    p=torch.tensor(xy,dtype=torch.float32)
    colors=['#157f83','#d45c47','#6554a4','#d5a133']
    g=Graph(name,[f's{i}' for i in range(len(p))],p.clone() if geo is None else torch.tensor(geo,dtype=torch.float32),p,
            torch.tensor(sorted(edges),dtype=torch.long),routes,loops,[colors[i%4] for i in range(len(routes))])
    g.validate()
    return g

def examples():
    return [
      make_graph('straight',[[-.8,0],[-.4,0],[0,0],[.4,0],[.8,0]],[list(range(5))],geo=[[-.8,-.12],[-.4,.16],[0,-.08],[.4,.11],[.8,0]]),
      make_graph('branch',[[-.8,0],[-.4,0],[0,0],[.4,.4],[.8,.8],[.4,-.4],[.8,-.8]],[[0,1,2,3,4],[0,1,2,5,6]]),
      make_graph('ring',[[.7*math.cos(t*math.pi/4+math.pi/8),.7*math.sin(t*math.pi/4+math.pi/8)] for t in range(8)],[list(range(8))],[True]),
      make_graph('shared_corridor',[[-.8,0],[-.4,0],[0,0],[.4,.4],[.8,.4],[.4,-.4],[.8,-.4]],[[0,1,2,3,4],[0,1,2,5,6]]),
      make_graph('parallel',[[-.8,-.4],[0,-.4],[.8,-.4],[-.8,.4],[0,.4],[.8,.4]],[[0,1,2],[3,4,5]]),
      make_graph('interchange',[[-.8,0],[-.4,0],[0,0],[.4,0],[.8,0],[0,-.8],[0,-.4],[0,.4],[0,.8]],[[0,1,2,3,4],[5,6,2,7,8]])]
