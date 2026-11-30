import copy
import torch
from subway_designer.synthetic import examples
from subway_designer.principles import design_cost,rich_batch,layout_features
from subway_designer.quality import LayoutQuality,preference_pairs
from subway_designer.model import GraphDiffusionModel
from subway_designer.diffusion import Diffusion

def test_design_is_reference_free_and_rejects_collapse_and_expansion():
    g=examples()[1];other=copy.deepcopy(g);other.target=torch.randn_like(g.target)*50
    p=g.geo.clone().requires_grad_();a=design_cost(p,g);b=design_cost(p,other)
    torch.testing.assert_close(a,b)
    assert design_cost(p*0.001,g)>a
    assert design_cost(p*100,g)>a
    a.backward();assert torch.isfinite(p.grad).all()

def test_rich_features_equivariant_and_target_independent():
    g=examples()[1];order=torch.tensor([5,2,0,6,1,4,3]);a=rich_batch([g]);b=rich_batch([g.permuted(order)])
    torch.testing.assert_close(a['rich_features'][:,order],b['rich_features'])
    torch.testing.assert_close(a['continuation'][:,order][:,:,order],b['continuation'])
    other=copy.deepcopy(g);other.target.fill_(100)
    torch.testing.assert_close(a['rich_features'],rich_batch([other])['rich_features'])

def test_quality_invariance_and_finite_coordinate_gradient():
    torch.manual_seed(7);g=examples()[1];m=LayoutQuality(16);p=g.target.clone().requires_grad_()
    a=m(p,g);a.backward();assert torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
    order=torch.tensor([5,2,0,6,1,4,3]);torch.testing.assert_close(a,m(p[order],g.permuted(order)),atol=2e-6,rtol=1e-5)
    torch.testing.assert_close(a,m(p*2+3,g),atol=2e-6,rtol=1e-5)

def test_differentiable_rollout_matches_inference_and_updates_generator():
    torch.manual_seed(5);g=examples()[1];b=rich_batch([g]);b.pop('target')
    m=GraphDiffusionModel(width=32,heads=4,encoder_layers=1,denoiser_layers=2,dropout=.1,geographic_residual=True,stable_blocks=True,rich_features=True)
    with torch.no_grad():m.output[-1].weight.normal_(std=.01)
    d=Diffusion(30,'clean');a=d.sample(m,b,steps=6,seed=12);z=d.differentiable_sample(m,b,steps=6,seed=12,grad_steps=2)
    torch.testing.assert_close(a,z)
    opt=torch.optim.AdamW(m.parameters(),lr=.001);before=m.output[-1].weight.detach().clone()
    q=LayoutQuality(16).requires_grad_(False)
    loss=design_cost(z[0],g)-.05*q(z[0],g);loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    assert m.output[-1].weight.grad.abs().sum()>0
    opt.step();assert not torch.equal(before,m.output[-1].weight)

def test_preferences_are_checked_and_keep_network():
    pairs=preference_pairs(examples(),seed=91)
    assert len(pairs)>8
    for g,good,bad,kind,delta in pairs:
        assert good.shape==bad.shape==g.geo.shape and delta>.02
        assert float(design_cost(bad,g))>float(design_cost(good,g))+.02

def test_quality_training_learns_simple_preferences():
    torch.manual_seed(6);pairs=preference_pairs(examples(),seed=18)
    m=LayoutQuality(16);opt=torch.optim.Adam(m.parameters(),lr=.003)
    cached=[(layout_features(a,g),layout_features(b,g)) for g,a,b,_,_ in pairs]
    for _ in range(70):
        loss=torch.stack([torch.nn.functional.softplus(.2+m.score_features(*b)-m.score_features(*a)) for a,b in cached]).mean()
        opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        assert sum(float(m.score_features(*a))>float(m.score_features(*b)) for a,b in cached)/len(cached)>.85
