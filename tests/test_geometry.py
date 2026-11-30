import torch
from subway_designer.synthetic import examples,make_graph
from subway_designer.losses import geometric_losses,weighted_geometry,octilinear_loss,turning_loss,route_triples,detour_loss

def test_octilinear_angles():
    edges=torch.tensor([[0,1]])
    for end in [[1.,0.],[0.,1.],[1.,1.],[-1.,1.]]:
        assert octilinear_loss(torch.tensor([[0.,0.],end]),edges)<1e-6
    assert octilinear_loss(torch.tensor([[0.,0.],[1.,.4]]),edges)>.5

def test_s_shape_penalized_even_when_angles_allowed():
    g=examples()[0];s=torch.tensor([[-.8,0.],[-.4,.4],[0.,.4],[.4,0.],[.8,0.]])
    triples=route_triples(g.routes,g.loops)
    assert turning_loss(s,triples)>turning_loss(g.target,triples)+.1
    assert detour_loss(s,g.routes,g.loops)>detour_loss(g.target,g.routes,g.loops)+.01
    assert octilinear_loss(s,g.edges)<1e-5

def test_density_and_frame_avoid_trivial_scale_solutions():
    g=examples()[-1]
    normal=geometric_losses(g.target,g);small=geometric_losses(g.target*.01,g);huge=geometric_losses(g.target*10,g)
    assert small['station_clearance']>normal['station_clearance']+.1
    assert huge['frame']>normal['frame']+1

def test_shared_tracks_not_treated_as_independent_collisions():
    g=examples()[3];parts=geometric_losses(g.target,g)
    assert parts['edge_clearance']<1e-6
    assert len(g.edges)==6  # Common segment is not duplicated per route.

def test_new_crossing_and_unrelated_station_on_edge():
    g=make_graph('two_edges',[[-.8,-.5],[.8,-.5],[-.8,.5],[.8,.5]],[[0,1],[2,3]])
    crossed=torch.tensor([[-.8,-.8],[.8,.8],[-.8,.8],[.8,-.8]])
    assert geometric_losses(crossed,g)['crossing']>geometric_losses(g.target,g)['crossing']+.1
    g2=make_graph('near_station',[[-.8,0],[.8,0],[0,.5],[0,.8]],[[0,1],[2,3]])
    p=g2.target.clone();p[2]=torch.tensor([0.,0.])
    assert geometric_losses(p,g2)['station_edge_clearance']>geometric_losses(g2.target,g2)['station_edge_clearance']

def test_ring_area_prevents_flattening_and_inversion():
    g=examples()[2];flat=g.target.clone();flat[:,1]=0
    flipped=g.target.clone();flipped[:,1]*=-1
    assert geometric_losses(g.target,g)['ring_area']<1e-6
    assert geometric_losses(flat,g)['ring_area']>.5
    assert geometric_losses(flipped,g)['ring_area']>1
    assert geometric_losses(flat,g)['detour']==0

def test_losses_have_finite_gradients_including_collapsed_edges():
    for g in examples():
        for p in [g.target.clone(),torch.zeros_like(g.target),g.target+torch.randn_like(g.target)*.1]:
            p.requires_grad_();parts=geometric_losses(p,g);total=weighted_geometry(parts)
            assert torch.isfinite(total)
            total.backward();assert torch.isfinite(p.grad).all(),g.name

def test_distant_collinear_segments_are_not_crossings():
    g=examples()[0]
    assert geometric_losses(g.target,g)['crossing']<1e-6

def test_asymmetric_density_does_not_force_center_of_mass_to_origin():
    g=make_graph('asymmetric',[[-.8,0],[.5,0],[.7,0],[.8,0]],[[0,1,2,3]])
    assert geometric_losses(g.target,g)['frame']<1e-6
