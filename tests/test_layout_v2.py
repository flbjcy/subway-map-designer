import torch
from subway_designer.data import collate
from subway_designer.diffusion import Diffusion
from subway_designer.model import GraphDiffusionModel
from subway_designer.synthetic import make_graph,examples
from subway_designer.losses import geometric_losses,edge_vector_loss
from subway_designer.objective import objective,make_input


def test_deep_collision_has_escape_gradient_and_can_be_untangled():
    g=make_graph('cross',[[-.8,-.5],[.8,-.5],[-.8,.5],[.8,.5]],[[0,1],[2,3]])
    p=torch.tensor([[-.8,-.7],[.8,.8],[-.8,.7],[.8,-.8]],requires_grad=True)
    initial=float(geometric_losses(p,g)['collision'].detach())
    opt=torch.optim.Adam([p],lr=.02)
    for _ in range(100):
        opt.zero_grad();loss=geometric_losses(p,g)['collision'];loss.backward()
        assert torch.isfinite(p.grad).all()
        if _==0: assert p.grad.norm()>.1
        opt.step()
    assert geometric_losses(p,g)['collision']<initial*.05


def test_unrelated_edges_do_not_quadratically_dilute_collision():
    xy=[[-.8,-.5],[.8,-.5],[-.8,.5],[.8,.5]]
    g=make_graph('small',xy,[[0,1],[2,3]])
    p=torch.tensor([[-.8,-.8],[.8,.8],[-.8,.8],[.8,-.8]])
    small=geometric_losses(p,g)['collision']
    extra=[[10.,10.],[11.,10.],[20.,20.],[21.,20.]]
    big=make_graph('large',xy+extra,[[0,1],[2,3],[4,5],[6,7]])
    large=geometric_losses(torch.cat([p,torch.tensor(extra)]),big)['collision']
    # Different density gap is intentional; penalty must retain substantial force.
    assert large>small*.45


def test_edge_vectors_detect_reversed_station_order():
    g=examples()[0]
    assert edge_vector_loss(g.target,g.target,g.edges)==0
    assert edge_vector_loss(g.target.flip(0),g.target,g.edges)>.5


def test_clean_sampler_oracle_and_reference_free_input():
    g=examples()[0];batch=collate([g]);d=Diffusion(100,'clean')
    class Oracle(torch.nn.Module):
        def encode(self,batch):return None
        def forward(self,x,t,batch,condition=None):return g.target[None].expand_as(x)
    result=d.sample(Oracle(),{k:v for k,v in batch.items() if k!='target'},steps=10,clip=None)
    torch.testing.assert_close(result[0],g.target)


def test_clean_residual_starts_at_geo_and_learns_at_high_noise():
    g=examples()[0];batch=collate([g]);d=Diffusion(100,'clean')
    m=GraphDiffusionModel(width=32,heads=4,encoder_layers=1,denoiser_layers=1,dropout=0,geographic_residual=True)
    t=torch.tensor([99]);eps=torch.randn_like(batch['target']);x,t=make_input(d,batch,t,eps)
    pred=m(x,t,batch);torch.testing.assert_close(pred,batch['geo'])
    loss,terms=objective(pred,x,eps,t,batch,[g],d,dict(edge_vector_weight=.15),1)
    loss.backward();assert m.output[-1].weight.grad.norm()>0
    assert torch.isfinite(loss)
    a=d.sample(m,batch,steps=5,seed=4)
    b=d.sample(m,{k:v for k,v in batch.items() if k!='target'},steps=5,seed=4)
    torch.testing.assert_close(a,b)


def test_existing_crossing_and_shared_tracks_are_exempt():
    g=make_graph('legitimate',[[-.8,-.8],[.8,.8],[-.8,.8],[.8,-.8]],[[0,1],[2,3]])
    assert geometric_losses(g.target,g)['collision']==0
    g=examples()[3]
    assert geometric_losses(g.target,g)['collision']==0


def test_geometry_curriculum_untangles_without_station_collapse():
    from subway_designer.evaluate import metrics
    g=make_graph('cross',[[-.8,-.5],[.8,-.5],[-.8,.5],[.8,.5]],[[0,1],[2,3]])
    p=torch.tensor([[-.8,-.7],[.8,.8],[-.8,.7],[.8,-.8]],requires_grad=True)
    opt=torch.optim.Adam([p],lr=.02)
    for step in range(1,201):
        opt.zero_grad();parts=geometric_losses(p,g)
        ramp=min(1,max(0,(step-50)/50))
        loss=(p-g.target).square().mean()+.15*edge_vector_loss(p,g.target,g.edges)+ramp*(.05*parts['collision']+.15*parts['station_clearance'])
        loss.backward();opt.step()
    result=metrics(p.detach(),g)
    assert result['introduced_crossings']==0
    assert result['minimum_station_distance']>.2
    assert result['coordinate_rmse']<.01
