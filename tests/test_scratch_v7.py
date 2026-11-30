import pytest
import copy,json
from pathlib import Path
from unittest.mock import patch
import torch
from subway_designer.train_scratch import initialize_scratch
from subway_designer.synthetic import examples
from subway_designer.principles import rich_batch
from subway_designer.straight import straight_cost

def small_config():
    return dict(initialization='from_scratch',reference_regularization=0.,timesteps=30,
        model=dict(width=32,heads=4,encoder_layers=1,denoiser_layers=2,dropout=0.,geographic_residual=True,stable_blocks=True,rich_features=True),
        refiner=dict(width=32,layers=1,heads=4))

def test_fresh_initialization_never_loads_weights_and_starts_from_geography():
    torch.manual_seed(31)
    with patch('torch.load',side_effect=AssertionError('Scratch initialization must not load a checkpoint')):
        model,refiner,diffusion=initialize_scratch(small_config(),'cpu')
    g=examples()[0];b=rich_batch([g]);b.pop('target')
    p=refiner(diffusion.sample(model,b,steps=6,seed=9),b,g)
    torch.testing.assert_close(p,g.geo,atol=1e-6,rtol=1e-6)
    torch.manual_seed(32);other,_,_=initialize_scratch(small_config(),'cpu')
    assert not torch.equal(model.feature_embed.weight,other.feature_embed.weight)

def test_reference_independence_includes_network_gradients():
    torch.manual_seed(7);g=examples()[0];other=copy.deepcopy(g);other.target=torch.randn_like(g.target)*100
    model,refiner,diffusion=initialize_scratch(small_config(),'cpu')
    gradients=[]
    for graph in [g,other]:
        model.zero_grad(set_to_none=True);refiner.zero_grad(set_to_none=True)
        b=rich_batch([graph]);b.pop('target')
        raw=diffusion.differentiable_sample(model,b,steps=6,grad_steps=2,seed=19)
        q=refiner(raw,b,graph);loss,_=straight_cost(q,graph,free_layout=True);loss.backward()
        gradients.append([p.grad.detach().clone() for m in [model,refiner] for p in m.parameters() if p.grad is not None])
    for a,b in zip(*gradients):torch.testing.assert_close(a,b)
    assert sum(float(x.abs().sum()) for x in gradients[0])>0
    assert all(torch.isfinite(x).all() for x in gradients[0])

def test_scratch_data_has_no_schematic_targets_and_keeps_reserved_split():
    root=Path(__file__).resolve().parents[1]/'data/principles_v7_geographic'
    if not (root/'manifest.json').exists():pytest.skip('Full local training dataset is not distributed')
    m=json.loads((root/'manifest.json').read_text())
    assert len(m['train'])==103 and sum(map(len,m['train'].values()))==104
    assert not any(m['paired'].values())
    assert not set(m['train'])&set(m['validation'])
    assert not {'beijing','boston','wuxi','macau','xian'}&(set(m['train'])|set(m['validation']))
    for names in list(m['train'].values())+list(m['validation'].values()):
        for name in names:
            d=json.loads((root/(name+'.json')).read_text());assert d['geo']==d['target']


def test_free_layout_does_not_require_geographic_edge_directions():
    g=examples()[1]
    # A half-turn keeps all topology and design properties but reverses geographic bearings.
    a,_=straight_cost(g.geo,g,free_layout=True)
    b,_=straight_cost(-g.geo,g,free_layout=True)
    torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-6)
    constrained,_=straight_cost(-g.geo,g)
    assert constrained>b
