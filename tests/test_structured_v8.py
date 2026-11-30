import pytest
import json
from pathlib import Path
import torch
from subway_designer.data import Graph
from subway_designer.prepare_v4 import edges_for
from subway_designer.structured import decode,audit,structured_cost,turn_labels
from subway_designer.curate_humans import trails,group,DEV,RESERVED

def graph(points,routes,loops=None):
    loops=loops or [False]*len(routes);xy=torch.tensor(points,dtype=torch.float32)
    return Graph('toy',[f'n{i}' for i in range(len(xy))],xy,xy,edges_for(routes,loops),routes,loops,['#336699']*len(routes))
def heads(g):
    return dict(anchors=g.geo.clone().requires_grad_(),turn=torch.full((len(g.ids),),-2.,requires_grad=True),corner=torch.ones(len(g.ids),requires_grad=True),gap=torch.zeros(len(g.ids),requires_grad=True))

def test_exact_geometry_and_station_order():
    g=graph([[0,0],[.2,.05],[.3,.35],[.65,.4],[.9,.6]],[[0,1,2,3,4]])
    h=heads(g);d=decode(g,h);m=audit(d,g)
    assert m['max_path_angle_degrees']<.001 and m['stations_preserved'] and m['edges_preserved']
    assert len(d['chains'])==1 and m['internal_corners']<=1
    lengths=torch.stack([torch.linalg.vector_norm(p[1:]-p[:-1],dim=-1).sum() for p in d['edge_paths'].values()])
    assert torch.all(lengths>0) and (lengths.max()-lengths.min())<1e-4
    loss,_=structured_cost(d,g,h);loss.backward()
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in h.values())

def test_shared_tracks_junctions_and_cycles():
    g=graph([[-.8,0],[-.4,0],[0,0],[.4,.2],[.8,.4],[0,.8],[.4,.8]],[[0,1,2,3,4],[5,2,3,4],[2,3,6,5]],[False,False,True])
    d=decode(g,heads(g));assert len(d['edge_paths'])==len(g.edges)
    for (a,b),path in d['edge_paths'].items():
        torch.testing.assert_close(path[0],d['positions'][a]);torch.testing.assert_close(path[-1],d['positions'][b])
    assert audit(d,g)['max_path_angle_degrees']<.001

def test_pure_ring_does_not_close_to_zero_chord():
    g=graph([[0,.8],[.6,.4],[.7,-.3],[0,-.8],[-.7,-.3],[-.6,.4]],[[0,1,2,3,4,5]],[True])
    d=decode(g,heads(g));assert len(d['chains'])>=3
    assert all(torch.linalg.vector_norm(p[-1]-p[0])>.01 for p in d['edge_paths'].values())
    order=torch.tensor([4,1,5,0,3,2]);pg=g.permuted(order);ph={k:v[order] for k,v in heads(g).items()};pd=decode(pg,ph)
    torch.testing.assert_close(pd['positions'],d['positions'][order])

def test_branch_decomposition_retains_every_edge():
    es={(0,1),(1,2),(1,3),(3,4),(4,1),(4,5)};routes=trails(es)
    assert {tuple(sorted(e)) for r in routes for e in zip(r,r[1:])}=={tuple(sorted(e)) for e in es}

def test_frozen_human_gate_and_split_integrity():
    root=Path(__file__).parents[1]/'data/structured_v8'
    if not (root/'manifest.json').exists():pytest.skip('Full local training dataset is not distributed')
    m=json.loads((root/'manifest.json').read_text())
    assert m['launch_ready']
    training=set(m['train'])|set(m['geographic_train']);validation=set(m['validation'])|set(m['geographic_validation'])
    assert not training&validation and not training&(DEV|RESERVED)
    assert group('Wienn')=='vienna' and group('Jersey-City')=='newyorkcity'
    for key,v in m['records'].items():
        if v['kind']=='geographic_only':continue
        assert v['visual_review']=='passed'
        assert v['metrics']['collapsed_edges']==v['metrics']['chord_crossings']==v['metrics']['unrelated_edge_overlaps']==0
        if v['kind']=='local_induced_motif':assert v['metrics']['axis_fraction']>=.95
        g=Graph.from_dict(json.loads((root/(key+'.json')).read_text()));g.validate()
