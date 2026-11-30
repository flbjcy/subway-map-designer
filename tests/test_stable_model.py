import torch
from subway_designer.model import GraphDiffusionModel,EncoderBlock,DenoiserBlock
from subway_designer.data import collate
from subway_designer.synthetic import examples
from subway_designer.diffusion import Diffusion


def test_stable_residual_branches_bound_forward_growth():
    torch.manual_seed(44);b=collate([examples()[1]])
    block=DenoiserBlock(32,4,0,stable=True)
    with torch.no_grad():
        for p in block.parameters():p.mul_(100)
    x=torch.randn(1,7,32);condition=torch.randn_like(x);time=torch.randn(1,32)*1e5
    out=block(x,condition,time,b)
    # Each of three normalized residual branches contributes at most 0.1 RMS.
    assert (out-x).square().mean().sqrt()<=.30001
    out.square().mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in block.parameters() if p.grad is not None)


def test_stable_model_remains_equivariant_and_reference_free():
    torch.manual_seed(42);g=examples()[1];b=collate([g]);order=torch.tensor([5,2,0,6,1,4,3])
    m=GraphDiffusionModel(width=32,heads=4,encoder_layers=2,denoiser_layers=3,dropout=0,geographic_residual=True,stable_blocks=True).eval()
    with torch.no_grad():m.output[-1].weight.normal_(std=.01)
    noise=torch.randn_like(b['geo']);t=torch.tensor([40])
    a=m(noise,t,b);z=m(noise[:,order],t,collate([g.permuted(order)]))
    torch.testing.assert_close(a[:,order],z,rtol=1e-5,atol=1e-5)
    assert (a-b['geo']).std(dim=1).mean()>.001
    d=Diffusion(50,'clean');a=d.sample(m,b,steps=5);z=d.sample(m,{k:v for k,v in b.items() if k!='target'},steps=5)
    torch.testing.assert_close(a,z)
