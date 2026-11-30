import json,random,sys
from pathlib import Path
import pytest
import torch
from subway_designer.data import Graph
from subway_designer import train_structured as train
from subway_designer.structured import decode,audit
from test_structured_v8 import graph,heads

def test_tiny_corner_piece_has_accurate_geometry_and_finite_gradients():
    g=graph([[-.14424492,.15633236],[.1,.1],[.43,-.12]],[[0,1,2]])
    h=heads(g)
    # A station almost coincides with the corner. Exercise both corner choices.
    for logit in [-.001,.001,2.75]:
        hh={k:v.detach().clone().requires_grad_() for k,v in h.items()}
        hh['corner'].data.fill_(logit)
        layout=decode(g,hh);row=audit(layout,g)
        assert row['max_path_angle_degrees']<.00001
        layout['positions'].square().sum().backward()
        assert torch.isfinite(hh['anchors'].grad).all()

def test_conditioning_dropout_does_not_replace_geometry_reference(monkeypatch):
    g=graph([[-.8,-.5],[-.3,0],[.3,0],[.8,.5]],[[0,1,2,3]])
    monkeypatch.setattr(train,'augment',lambda g:g)
    class FixedPrediction:
        def __call__(self,noisy,t,batch):return g.target[None].clone().requires_grad_()
    class Heads:
        def __call__(self,p,batch):
            h=heads(g);h['anchors']=p[0];return h
    diffusion=train.Diffusion(10,'clean')
    costs=[]
    for drop in [False,True]:
        monkeypatch.setattr(train,'human_condition',lambda gg,paired:Graph(gg.name,gg.ids,torch.zeros_like(gg.geo) if drop else gg.geo,gg.target,gg.edges,gg.routes,gg.loops,gg.colors))
        random.seed(1);torch.manual_seed(1)
        loss,stats=train.human_loss(FixedPrediction(),Heads(),diffusion,g,{'paired':False,'kind':'full_network'},'cpu',1)
        loss.backward();assert torch.isfinite(loss)
        costs.append(stats['decoder_geometry'])
    assert costs[0]==costs[1] and costs[1]<2

def test_angle_warning_saves_diagnostic_without_aborting(tmp_path):
    g=graph([[0,0],[.5,.2],[.8,.6]],[[0,1,2]])
    layout=decode(g,heads(g));row=dict(city=g.name,seed=7,cost=.2,**audit(layout,g))
    row.update(angle_quality_pass=False,meaningful_max_path_angle_degrees=.21)
    assert train.check_evaluation(g,layout,row,tmp_path,4000) is False
    assert (tmp_path/'diagnostic-toy-7.json').exists()
    row['edges_preserved']=False
    with pytest.raises(train.LayoutIntegrityError):train.check_evaluation(g,layout,row,tmp_path,4000)

@pytest.mark.parametrize('with_spacing',[False,True])
def test_evaluation_exception_has_current_checkpoint_and_resumes(tmp_path,monkeypatch,with_spacing):
    g=graph([[-.8,-.5],[-.3,0],[.3,0],[.8,.5]],[[0,1,2,3]])
    def load(root,m,bank):
        city={'train':'trainhuman','geographic_train':'traingeo','geographic_validation':'devtest','validation':'humanvalidation'}[bank]
        gg=Graph(city,g.ids,g.geo,g.target,g.edges,g.routes,g.loops,g.colors)
        return {city:[(gg,dict(kind='full_network',paired=False))]}
    monkeypatch.setattr(train,'load',load)
    cfg=dict(seed=12,steps=2,initialization='from_scratch',lr=.0001,weight_decay=.01,warmup=1,geometry_weight=.2,geometry_warmup=5,ema_decay=.999,gradient_clip=1.,timesteps=1000,sample_steps=2,rollout_steps=2,grad_steps=1,save_every=1,eval_every=2,log_every=1,model=dict(width=16,heads=2,encoder_layers=1,denoiser_layers=1,dropout=.1,geographic_residual=True,stable_blocks=True,rich_features=True),heads=dict(width=16,layers=1,heads=2))
    if with_spacing:cfg['map_spacing']={}
    config=tmp_path/'config.json';config.write_text(json.dumps(cfg));data=tmp_path/'data';data.mkdir();(data/'manifest.json').write_text('{"launch_ready": true}')
    output=tmp_path/'interrupted';full=tmp_path/'full'
    def run(path,resume=False):
        monkeypatch.setattr(sys,'argv',['train','--config',str(config),'--data',str(data),'--output',str(path)]+(['--resume'] if resume else []))
        train.main()
    run(full)
    original=train.evaluate
    def fail(*args,**kwargs):
        if args[-1]==2:raise OSError(5,'simulated transient filesystem interruption')
        return original(*args,**kwargs)
    monkeypatch.setattr(train,'evaluate',fail)
    with pytest.raises(OSError):run(output)
    ck=torch.load(output/'last.pt',weights_only=False)
    assert ck['step']==2 and ck['evaluation_pending']
    report=json.loads((output/'failure.json').read_text())
    assert report['last_checkpoint_step']==2 and report['retryable']
    monkeypatch.setattr(train,'evaluate',original);run(output,True)
    repaired=torch.load(output/'last.pt',weights_only=False);reference=torch.load(full/'last.pt',weights_only=False)
    assert repaired['step']==2 and not repaired['evaluation_pending']
    for name in ['model','heads','ema','ema_heads']:
        for key in repaired[name]:torch.testing.assert_close(repaired[name][key],reference[name][key],rtol=0,atol=0)
    assert json.loads((output/'status.json').read_text())['state']=='complete'
