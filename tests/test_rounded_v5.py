import torch
from subway_designer.rounded import RoundedRefiner,curve_geometry,routed_losses,export_paths
from subway_designer.principles import rich_batch
from subway_designer.synthetic import examples,make_graph

def test_exact_allowed_directions_and_arc_tangency():
    g=make_graph('corners',[[0,0],[.8,.3],[-.4,.7],[.9,-.8]],[[0,1,2,3]])
    m=RoundedRefiner(width=32,layers=1,heads=4).eval();q,r=m(g.geo[None],rich_batch([g]),g);c=curve_geometry(r)
    for u in [r['corner']-r['a'],r['b']-r['corner']]:
        dx,dy=u.unbind(-1);allowed=torch.minimum(torch.minimum(dx.abs(),dy.abs()),(dx.abs()-dy.abs()).abs())
        assert (allowed<1e-6).all()
    mask=c['active'];rad1=c['start']-c['center'];rad2=c['end']-c['center']
    assert ((rad1*c['first']).sum(-1)[mask].abs()<1e-6).all()
    assert ((rad2*c['last']).sum(-1)[mask].abs()<1e-6).all()
    torch.testing.assert_close(rad1.norm(dim=-1)[mask],c['radius'][mask])
    torch.testing.assert_close(rad2.norm(dim=-1)[mask],c['radius'][mask])
    torch.testing.assert_close(c['points'][:,1][mask],c['start'][mask])
    torch.testing.assert_close(c['points'][:,-2][mask],c['end'][mask],atol=1e-6,rtol=1e-5)
    exported=export_paths(q,r,g);assert exported['station_ids']==g.ids and exported['edges']==g.edges.tolist()

def test_straight_and_zero_leg_degeneracies_have_finite_gradients():
    for g in examples()[:3]:
        m=RoundedRefiner(width=32,layers=1,heads=4);q,r=m(g.geo[None],rich_batch([g]),g)
        loss,parts=routed_losses(q,r,g);loss.backward()
        assert torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
        assert m.offset.weight.grad.abs().sum()>0

def test_routing_collision_penalty_detects_unconnected_crossing():
    g=make_graph('cross',[[-.8,0],[.8,0],[0,-.8],[0,.8]],[[0,1],[2,3]],geo=[[-.8,-.3],[.8,-.3],[-.8,.3],[.8,.3]])
    m=RoundedRefiner(width=32,layers=1,heads=4).eval()
    q,r=m(g.target[None],rich_batch([g]),g);_,parts=routed_losses(q,r,g)
    assert parts['routed_collision']>0
