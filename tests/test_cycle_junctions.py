"""A loop attached at one interchange must keep that interchange fixed."""
import torch
from subway_designer.data import Graph
from subway_designer.prepare_v4 import edges_for
from subway_designer.structured import topology,decode,audit

def fixture():
 xy=torch.tensor([[-.7,0],[-.4,.5],[.2,.6],[.7,.2],[.4,-.5],[-.2,-.6],[-.2,-.9]])
 routes=[[5,0,1,2,3,4,5],[5,6]];loops=[True,False]
 return Graph('loop_with_branch',[f'n{i}' for i in range(7)],xy,xy.clone(),edges_for(routes,loops),routes,loops,['#336699','#993333'])

def test_cycle_keeps_original_junction_at_a_chain_boundary():
 g=fixture();t=topology(g)
 assert all(5 not in seq[1:-1] for seq in t['chains'])
 h=dict(anchors=g.geo,turn=torch.full((7,),-2.),corner=torch.ones(7),gap=torch.zeros(7))
 d=decode(g,h);assert audit(d,g)['endpoints_preserved']
 for (u,v),path in d['edge_paths'].items():
  torch.testing.assert_close(path[0],d['positions'][u],atol=1e-12,rtol=0)
  torch.testing.assert_close(path[-1],d['positions'][v],atol=1e-12,rtol=0)
 order=torch.tensor([4,1,6,0,3,5,2]);pg=g.permuted(order)
 pd=decode(pg,{k:v[order] for k,v in h.items()})
 torch.testing.assert_close(pd['positions'],d['positions'][order])
