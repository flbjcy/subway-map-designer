import torch
from subway_designer.spacing import arc_intervals,spacing_terms,spacing_audit,DEFAULTS
from subway_designer.structured import topology,decode,structured_cost
from test_structured_v8 import graph,heads

def direct_layout(q,g):
    return dict(positions=q,chains=topology(g)['chains'],edge_paths={tuple(sorted((a,b))):torch.stack([q[min(a,b)],q[max(a,b)]]) for a,b in g.edges.tolist()})

def objective(q,g):
    return spacing_terms(arc_intervals(direct_layout(q,g),g),g,topology(g)['chains'],DEFAULTS)[0]

def test_arc_length_counts_bends_but_not_extra_stations():
    g=graph([[0,0],[1,1],[2,1]],[[0,1,2]])
    layout=direct_layout(g.geo,g)
    layout['edge_paths'][(0,1)]=torch.tensor([[0.,0.],[1.,0.],[1.,1.]])
    torch.testing.assert_close(arc_intervals(layout,g),torch.tensor([2.,1.]))
    layout['edge_paths'][(0,1)]=torch.tensor([[0.,0.],[.5,0.],[1.,0.],[1.,1.]])
    torch.testing.assert_close(arc_intervals(layout,g),torch.tensor([2.,1.]))

def test_long_tail_receives_shortening_gradient():
    g=graph([[0,0],[.1,0],[.2,0],[.3,0],[.4,0],[.9,0]],[[0,1,2,3,4,5]])
    q=g.geo.clone().double().requires_grad_();before=objective(q,g);before.backward()
    assert q.grad[-1,0]>0 and torch.isfinite(q.grad).all()
    moved=q.detach().clone();moved[-1]-=.001*q.grad[-1]
    assert objective(moved,g)<before.detach()
    assert torch.linalg.vector_norm(moved[-1]-moved[-2])<.5
    row=spacing_audit(arc_intervals(direct_layout(q,g),g),g)
    assert row['path_spacing_maximum_ratio']>4.9

def test_short_interval_is_penalized_and_equal_spacing_is_free():
    g=graph([[0,0],[.2,0],[.4,0],[.6,0],[.8,0]],[[0,1,2,3,4]])
    assert objective(g.geo,g)<1e-12
    q=g.geo.clone();q[-1]=torch.tensor([.61,0.])
    assert objective(q,g)>.01

def test_rescaling_cannot_remove_relative_outliers_and_collapse_is_not_free():
    g=graph([[0,0],[.1,0],[.2,0],[.3,0],[.8,0]],[[0,1,2,3,4]])
    a=objective(g.geo,g)
    torch.testing.assert_close(objective(2*g.geo,g),a)
    torch.testing.assert_close(objective(.5*g.geo,g),a)
    q=torch.zeros_like(g.geo,requires_grad=True);collapsed=objective(q,g);collapsed.backward()
    assert collapsed>.3 and torch.isfinite(q.grad).all()

def test_shared_tracks_do_not_double_weight_global_spacing():
    points=[[0,0],[.1,0],[.2,0],[.3,0],[.8,0]]
    a=graph(points,[[0,1,2,3,4]])
    b=graph(points,[[0,1,2,3,4],[0,1,2,3,4]])
    torch.testing.assert_close(objective(a.geo,a),objective(b.geo,b))

def test_disabled_spacing_is_the_control_and_new_terms_have_finite_gradients():
    g=graph([[-.8,0],[-.6,0],[-.4,0],[-.2,0],[.8,.6]],[[0,1,2,3,4]])
    h=heads(g)
    with torch.no_grad():h['turn'][2]=2.
    layout=decode(g,h)
    baseline,_=structured_cost(layout,g,h)
    disabled,parts=structured_cost(layout,g,h,spacing=dict(DEFAULTS,edge_weight=0.,corridor_weight=0.,local_weight=0.))
    torch.testing.assert_close(baseline,disabled,rtol=0,atol=0)
    augmented,parts=structured_cost(layout,g,h,spacing=DEFAULTS)
    assert augmented>baseline and parts['map_spacing_cost']>0
    augmented.backward()
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in h.values())
