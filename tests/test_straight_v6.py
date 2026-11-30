import copy
import torch
from subway_designer.synthetic import make_graph,examples
from subway_designer.straight import StraightRefiner,straight_cost,straight_losses,audit,selection
from subway_designer.principles import rich_batch

def test_staircases_and_s_bends_cost_more_than_straight_sections():
    g=make_graph('line',[[-.8,0],[-.6,0],[-.4,0],[-.2,0],[0,0],[.2,0],[.4,0],[.6,0],[.8,0]],[list(range(9))])
    straight=straight_losses(g.target,g)
    for y in [[0,.12,0,-.12,0,.12,0,-.12,0],[0,0,.2,.2,.4,.4,.6,.6,.8]]:
        p=g.target.clone();p[:,1]=torch.tensor(y);bad=straight_losses(p,g)
        assert bad['section']>straight['section']+.01
        assert bad['turning']>straight['turning']+.05
    p=g.target.clone();p[:,1]=torch.tensor([0.,.1,.18,.1,0.,-.1,-.18,-.1,0.])
    assert straight_losses(p,g)['reversals']>0

def test_geometry_cannot_win_by_collapse_expansion_or_reference_leakage():
    g=examples()[1];p=g.geo.clone().requires_grad_();base,_=straight_cost(p,g)
    for bad in [p*.001,p*100]:assert straight_cost(bad,g)[0]>base
    other=copy.deepcopy(g);other.target=torch.randn_like(g.target)*100
    torch.testing.assert_close(base,straight_cost(p,other)[0])
    base.backward();assert torch.isfinite(p.grad).all()

def test_loops_and_junctions_do_not_flatten_or_flip_for_free():
    g=make_graph('ring',[[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]],[[0,1,2,3]],loops=[True])
    collapsed=g.geo.clone();collapsed[:,1]*=.001
    base=straight_losses(g.geo,g);bad=straight_losses(collapsed,g)
    assert bad['cycle_area']>base['cycle_area']+.01
    assert bad['extent']>base['extent']+.01
    j=make_graph('junction',[[0,0],[.7,0],[0,.7],[-.7,0]],[[1,0,2],[0,3]])
    flipped=j.geo.clone();flipped[:,1]*=-1
    assert straight_losses(flipped,j)['junction_order']>straight_losses(j.geo,j)['junction_order']

def test_no_bends_inserted_and_shared_stations_remain_single():
    torch.manual_seed(7);g=examples()[1];model=StraightRefiner(width=32,layers=1,heads=4)
    q=model(g.geo[None],rich_batch([g]),g)
    assert q.shape==g.geo.shape
    torch.testing.assert_close(q,g.geo)
    loss,_=straight_cost(q,g);loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert model.offset.weight.grad.abs().sum()>0

def test_node_reindexing_leaves_loss_unchanged():
    g=examples()[1];order=torch.tensor([5,2,0,6,1,4,3])
    torch.testing.assert_close(straight_cost(g.target,g)[0],straight_cost(g.target[order],g.permuted(order))[0],atol=1e-5,rtol=1e-5)

def test_validation_cannot_hide_new_crossings_with_lower_average_cost():
    row=dict(city='example',seed=1,introduced_crossings=0,collapsed_station_pairs=0,cost=1.,mean_turn_degrees=20.)
    baseline={'samples':[row]};bad={'samples':[dict(row,cost=.1,introduced_crossings=1)]}
    assert selection(bad,baseline)>selection(baseline,baseline)
    bad={'samples':[dict(row,cost=.1,collapsed_station_pairs=1)]}
    assert selection(bad,baseline)>selection(baseline,baseline)

def test_crossing_and_station_collapse_audits():
    g=make_graph('cross',[[-.8,-.3],[.8,-.3],[-.8,.3],[.8,.3]],[[0,1],[2,3]])
    p=torch.tensor([[-.8,0],[.8,0],[0,-.8],[0,.8]])
    assert audit(p,g)['introduced_crossings']==1
    p[1]=p[0];assert audit(p,g)['collapsed_station_pairs']>0
