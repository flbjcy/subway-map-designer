"""Controlled real-map experiments plus a bounded replay of the failed checkpoint."""
import argparse,json,random,time
from pathlib import Path
import torch
from .data import load_split,collate
from .model import GraphDiffusionModel
from .diffusion import Diffusion
from .objective import make_input,objective
from .evaluate import metrics
from .render import render_comparison


def compare(cfg,data,out,device,steps):
    graphs=load_split(data,'train')
    names=['hangzhou','nanning','wuhu']
    graphs=[next(g for g in graphs if g.name==name) for name in names]
    reports=[]
    for stable in [False,True]:
        random.seed(41);torch.manual_seed(41);torch.cuda.manual_seed_all(41)
        c=json.loads(json.dumps(cfg));c['model']['stable_blocks']=stable
        c['geometry_warmup_steps']=100;c['geometry_every']=1
        # All other model, objective, optimizer, inputs, and RNG settings match.
        m=GraphDiffusionModel(**c['model']).to(device);d=Diffusion(c['timesteps'],'clean').to(device)
        opt=torch.optim.AdamW(m.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
        b=collate(graphs,device);start=time.monotonic();max_hidden=0.
        def hook(module,inputs,out):
            nonlocal max_hidden
            max_hidden=max(max_hidden,float(out.detach().square().mean().sqrt()))
        handle=m.denoiser[-1].register_forward_hook(hook)
        for step in range(1,steps+1):
            m.train();t=torch.randint(d.timesteps,(len(graphs),),device=device);eps=torch.randn_like(b['target']);x,t=make_input(d,b,t,eps)
            pred=m(x,t,b);loss,terms=objective(pred,x,eps,t,b,graphs,d,c,step)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
            if step%100==0:print(json.dumps(dict(arm='stable' if stable else 'original',step=step,loss=float(loss.detach()),max_hidden_rms=max_hidden,seconds=time.monotonic()-start)),flush=True)
        handle.remove();rows=[];m.eval()
        for i,g in enumerate(graphs):
            batch=collate([g],device);sample=d.sample(m,batch,steps=50,seed=77+i)[0]
            delta=sample-g.geo.to(device)
            row=dict(city=g.name,generated=metrics(sample,g),geographic=metrics(g.geo.to(device),g),reference=metrics(g.target.to(device),g),displacement_std=float(delta.std(dim=0).mean()))
            rows.append(row);render_comparison(g,sample,out/f'{"stable" if stable else "original"}-{g.name}.png',subtitle=f'Controlled {steps}-update overfit diagnostic; not unseen-city evaluation')
        report=dict(stable=stable,steps=steps,seconds=time.monotonic()-start,max_hidden_rms=max_hidden,rows=rows)
        reports.append(report);(out/'comparison.json').write_text(json.dumps(reports,indent=2));torch.save(dict(model=m.state_dict(),config=c,step=steps),out/f'{"stable" if stable else "original"}.pt')
        del m,opt
        torch.cuda.empty_cache()
    return reports


def replay(checkpoint,data,out,device,count):
    state=torch.load(checkpoint,map_location=device,weights_only=False);cfg=state['config']
    m=GraphDiffusionModel(**cfg['model']).to(device);m.load_state_dict(state['model'])
    d=Diffusion(cfg['timesteps'],'clean').to(device);opt=torch.optim.AdamW(m.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay']);opt.load_state_dict(state['optimizer'])
    random.setstate(state['python_rng']);torch.set_rng_state(state['torch_rng'].cpu());torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda_rng']])
    graphs=load_split(data,'train')
    for step in range(state['step']+1,state['step']+count+1):
        m.train();gs=random.choices(graphs,k=cfg['batch_size']);b=collate(gs,device);t=torch.randint(d.timesteps,(len(gs),),device=device);eps=torch.randn_like(b['target']);x,t=make_input(d,b,t,eps)
        pred=m(x,t,b);loss,terms=objective(pred,x,eps,t,b,gs,d,cfg,step)
        opt.zero_grad(set_to_none=True);loss.backward(retain_graph=True)
        bad=[name for name,p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        grad_norm=torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad.detach()) for p in m.parameters() if p.grad is not None]))
        if bad or not torch.isfinite(grad_norm):
            result=dict(step=step,cities=[g.name for g in gs],loss=float(loss.detach()),gradient_norm=float(grad_norm),bad_parameters=bad,coordinate_gradients={})
            for key in ['primary','edge_vector','geometry']:
                grad=torch.autograd.grad(terms[key],pred,retain_graph=True)[0]
                result['coordinate_gradients'][key]=dict(finite=bool(torch.isfinite(grad).all()),max_abs=float(grad.abs().max()))
            (out/'failure-replay.json').write_text(json.dumps(result,indent=2));print(json.dumps(dict(event='failure_reproduced',**result)),flush=True)
            return
        torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        if step%100==0:print(json.dumps(dict(event='replay',step=step)),flush=True)
    result=dict(event='failure_not_reproduced',from_step=state['step'],through_step=step)
    (out/'failure-replay.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,default=600);p.add_argument('--device',default='cuda');a=p.parse_args()
    torch.set_num_threads(4);a.output.mkdir(parents=True,exist_ok=True)
    replay(a.checkpoint,a.data,a.output,a.device,400)
    compare(json.loads(a.config.read_text()),a.data,a.output,a.device,a.steps)
if __name__=='__main__':main()
