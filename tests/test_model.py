import torch
from subway_designer.data import collate
from subway_designer.model import GraphDiffusionModel
from subway_designer.diffusion import Diffusion
from subway_designer.synthetic import examples
from subway_designer.losses import noise_loss

def tiny():
    torch.manual_seed(7)
    return GraphDiffusionModel(width=32,heads=4,encoder_layers=1,denoiser_layers=1,dropout=0).eval()

def test_node_permutation_equivariance():
    model=tiny();g=examples()[1];order=torch.tensor([5,2,0,6,1,4,3]);noise=torch.randn(1,7,2);t=torch.tensor([57])
    a=model(noise,t,collate([g]))
    b=model(noise[:,order],t,collate([g.permuted(order)]))
    torch.testing.assert_close(a[:,order],b,atol=3e-6,rtol=3e-6)

def test_padding_does_not_change_real_stations():
    model=tiny();small,large=examples()[0],examples()[-1]
    one=collate([small]);batch=collate([small,large]);noise=torch.randn(2,len(large.ids),2);t=torch.tensor([43,52])
    a=model(noise[:1,:len(small.ids)],t[:1],one)
    b=model(noise,t,batch)
    torch.testing.assert_close(a[0],b[0,:len(small.ids)],atol=3e-6,rtol=3e-6)
    assert b[0,len(small.ids):].abs().sum()==0

def test_noisy_roundtrip_and_masked_loss():
    diff=Diffusion(100);g=examples()[0];batch=collate([g]);eps=torch.randn_like(batch['target']);t=torch.tensor([40])
    noisy=diff.add_noise(batch['target'],t,eps)
    torch.testing.assert_close(diff.clean_estimate(noisy,t,eps),batch['target'])
    pred=torch.zeros(1,4,2);noise=torch.zeros_like(pred);noise[:,2:]=999
    assert noise_loss(pred,noise,torch.tensor([[True,True,False,False]]))==0

def test_sampler_reproducible_bounded_and_topology_unchanged():
    m=tiny();g=examples()[1];before=g.edges.clone();batch=collate([g]);d=Diffusion(20)
    a=d.sample(m,batch,steps=5,seed=42);b=d.sample(m,batch,steps=5,seed=42)
    torch.testing.assert_close(a,b)
    assert torch.isfinite(a).all() and a.abs().max()<=1.10001
    torch.testing.assert_close(before,g.edges)

def test_training_step_updates_parameters():
    m=tiny().train();batch=collate(examples()[:2]);d=Diffusion(20);t=torch.tensor([5,8]);eps=torch.randn_like(batch['target']);x=d.add_noise(batch['target'],t,eps)
    old=m.output[-1].weight.detach().clone();opt=torch.optim.AdamW(m.parameters(),lr=.001)
    loss=noise_loss(m(x,t,batch),eps,batch['valid']);loss.backward();assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    opt.step();assert not torch.equal(old,m.output[-1].weight)

def test_sampling_does_not_read_reference_coordinates():
    m=tiny();batch=collate([examples()[0]]);d=Diffusion(20)
    reference_free={k:v for k,v in batch.items() if k!='target'}
    a=d.sample(m,batch,steps=5,seed=43)
    b=d.sample(m,reference_free,steps=5,seed=43)
    torch.testing.assert_close(a,b)
