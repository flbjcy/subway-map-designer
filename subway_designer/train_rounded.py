"""Long multi-city training with exact route geometry, EMA and resumable state."""
import argparse,copy,hashlib,json,math,random,signal,time
from pathlib import Path
import torch
from .data import Graph
from .model import GraphDiffusionModel
from .diffusion import Diffusion
from .principles import rich_batch
from .quality import LayoutQuality
from .rounded import RoundedRefiner,routed_losses,export_paths,geometry_audit
from .render_rounded import render_rounded
from .train_principles import write,save,emit

def load_records(root,manifest,split):
    return {city:[(Graph.from_dict(json.loads((root/(name+'.json')).read_text())),manifest['paired'][name]) for name in names] for city,names in manifest[split].items()}

def augment(g):
    rotations=[[[1.,0],[0,1]],[[0.,-1],[1,0]],[[-1.,0],[0,-1]],[[0.,1],[-1,0]]]
    matrix=torch.tensor(random.choice(rotations));matrix[0]*=random.choice([-1,1])
    return Graph(g.name,g.ids,g.geo@matrix,g.target@matrix,g.edges,g.routes,g.loops,g.colors)

@torch.no_grad()
def evaluate(model,refiner,diffusion,records,cfg,device,output,step):
    model.eval();refiner.eval();output.mkdir(parents=True,exist_ok=True);rows=[]
    for city,refs in records.items():
        g,_=refs[0];batch=rich_batch([g],device);batch.pop('target')
        for seed in [4421,4422]:
            raw=diffusion.sample(model,batch,steps=cfg['sample_steps'],seed=seed)
            q,path=refiner(raw,batch,g);loss,parts=routed_losses(q,path,g);audit=geometry_audit(q,path,g)
            row=dict(city=city,seed=seed,cost=float(loss),parts={k:float(v) for k,v in parts.items()},**audit);rows.append(row)
            if seed==4421:
                data=export_paths(q,path,g);data.update(step=step,seed=seed,metrics=row)
                write(output/(city+'.json'),data);render_rounded(data,output/city,subtitle=f'Unseen development network | update {step} | exact straight legs and tangent arcs')
    report=dict(step=step,samples=rows,mean_cost=sum(x['cost'] for x in rows)/len(rows),crossings=sum(x['sampled_curve_crossing_pairs'] for x in rows))
    write(output/'metrics.json',report);return report

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);ap.add_argument('--data',type=Path,required=True);ap.add_argument('--checkpoint',type=Path,required=True);ap.add_argument('--quality',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--device',default='cpu');ap.add_argument('--smoke',action='store_true');ap.add_argument('--resume',action='store_true');a=ap.parse_args()
    cfg=json.loads(a.config.read_text());manifest=json.loads((a.data/'manifest.json').read_text());train=load_records(a.data,manifest,'train');valid=load_records(a.data,manifest,'validation')
    if a.smoke:cfg.update(steps=2,save_every=2,eval_every=2,log_every=1,rollout_steps=3,grad_steps=2,sample_steps=3);train={k:train[k] for k in ['nanning','paris']};valid={'bart':valid['bart']}
    a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'protocol.json').exists() and not a.resume:raise RuntimeError('Existing run; explicit resume required')
    torch.set_num_threads(4 if a.device=='cuda' else 2);torch.manual_seed(cfg['seed']);random.seed(cfg['seed'])
    digest=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest();assert digest==cfg['initialization_sha256']
    original=torch.load(a.checkpoint,map_location=a.device,weights_only=False);mcfg=dict(original['config']['model'],rich_features=True)
    model=GraphDiffusionModel(**mcfg).to(a.device);missing,unexpected=model.load_state_dict(original['model'],strict=False);assert missing==['rich_embed.weight'] and not unexpected
    refiner=RoundedRefiner(**cfg['refiner']).to(a.device);diffusion=Diffusion(original['config']['timesteps'],'clean').to(a.device)
    stateq=torch.load(a.quality,map_location=a.device,weights_only=False);quality=LayoutQuality(stateq['width']).to(a.device);quality.load_state_dict(stateq['model']);quality.eval().requires_grad_(False)
    ema=copy.deepcopy(model).eval().requires_grad_(False);ema_refiner=copy.deepcopy(refiner).eval().requires_grad_(False)
    opt=torch.optim.AdamW([dict(params=model.parameters(),lr=cfg['generator_lr']),dict(params=refiner.parameters(),lr=cfg['refiner_lr'])],weight_decay=cfg['weight_decay'])
    data_hash=hashlib.sha256(b''.join(p.read_bytes() for p in sorted(a.data.glob('*.json')))).hexdigest();code_hash=hashlib.sha256(b''.join(p.read_bytes() for p in sorted(Path(__file__).parent.glob('*.py')))).hexdigest()
    protocol=dict(config=cfg,model=mcfg,train_cities=sorted(train),train_records=sum(map(len,train.values())),validation_cities=sorted(valid),paired_records=sum(paired for refs in train.values() for _,paired in refs),data_sha256=data_hash,code_sha256=code_hash,initialization_sha256=digest,quality_sha256=hashlib.sha256(a.quality.read_bytes()).hexdigest(),parameter_count=sum(p.numel() for m in [model,refiner] for p in m.parameters()),device=a.device,smoke=a.smoke,selection='EMA, prioritize sampled routed crossing pairs per edge, then mean routed geometry cost. Human references not used for development score.')
    start=0;best=None;stop=[False];last_eval=None
    if a.resume:
        ck=torch.load(a.output/'last.pt',map_location=a.device,weights_only=False);assert ck['protocol']==protocol,'Resume data/code/config changed'
        for name,module in [('model',model),('refiner',refiner),('ema',ema),('ema_refiner',ema_refiner)]:module.load_state_dict(ck[name])
        opt.load_state_dict(ck['optimizer']);start=ck['step'];best=ck['best'];last_eval=ck['evaluation'];random.setstate(ck['python_rng']);torch.set_rng_state(ck['torch_rng'].cpu())
        if a.device=='cuda':torch.cuda.set_rng_state_all([x.cpu() for x in ck['cuda_rng']])
    write(a.output/'protocol.json',protocol)
    signal.signal(signal.SIGUSR1,lambda *_:stop.__setitem__(0,True));signal.signal(signal.SIGTERM,lambda *_:stop.__setitem__(0,True))
    parameters=list(model.parameters())+list(refiner.parameters());started=time.monotonic();activation={}
    def monitor(name):
        def hook(module,inputs,value):
            rms=float(value.detach().square().mean().sqrt());activation[name]=rms
            if rms>50 or not torch.isfinite(value).all():raise FloatingPointError(f'Invalid activation {name} {rms}')
        return hook
    model.encoder_norm.register_forward_hook(monitor('encoder'));model.denoiser[-1].register_forward_hook(monitor('denoiser'))
    def checkpoint(step):
        return dict(step=step,model=model.state_dict(),refiner=refiner.state_dict(),ema=ema.state_dict(),ema_refiner=ema_refiner.state_dict(),optimizer=opt.state_dict(),protocol=protocol,best=best,evaluation=last_eval,python_rng=random.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if a.device=='cuda' else [])
    if start==0:
        last_eval=evaluate(ema,ema_refiner,diffusion,valid,cfg,a.device,a.output/'initial',0)
        best=(sum(r['sampled_curve_crossing_pairs']/r['edge_count'] for r in last_eval['samples'])/len(last_eval['samples']),last_eval['mean_cost'])
        save(a.output/'best.pt',checkpoint(0));save(a.output/'last.pt',checkpoint(0))
        emit(a.output,dict(stage='start',**protocol,initial_evaluation=last_eval))
    cities=sorted(train);sampling_weights=[math.sqrt(min(300,max(10,max(len(g.ids) for g,_ in train[c])))) for c in cities]
    for step in range(start+1,cfg['steps']+1):
        city=cities[(step-1)%len(train)] if a.smoke else random.choices(cities,weights=sampling_weights,k=1)[0]
        g,paired=random.choice(train[city]);g=augment(g);batch=rich_batch([g],a.device);target=batch.pop('target')
        model.train();refiner.train();opt.zero_grad(set_to_none=True)
        scale=min(1,step/cfg['warmup'])*(.1+.9*(1+math.cos(math.pi*step/cfg['steps']))/2)
        for group,base in zip(opt.param_groups,[cfg['generator_lr'],cfg['refiner_lr']]):group['lr']=base*scale
        try:
            raw=diffusion.differentiable_sample(model,batch,steps=cfg['rollout_steps'],grad_steps=cfg['grad_steps'],seed=cfg['seed']+step)
            q,path=refiner(raw,batch,g);geometry,parts=routed_losses(q,path,g)
            score=quality(q,g);regularizer=q.sum()*0
            if paired:
                t=torch.randint(diffusion.timesteps,(1,),device=a.device);eps=torch.randn_like(target);noisy=diffusion.add_noise(target,t,eps)
                pred=model(noisy,t,batch);regularizer=(pred-target).square().mean()
            loss=geometry-cfg['quality_weight']*min(1,step/5000)*score+cfg['reference_regularization']*regularizer
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            loss.backward();grad=torch.nn.utils.clip_grad_norm_(parameters,cfg['gradient_clip'],error_if_nonfinite=True);opt.step()
            with torch.no_grad():
                decay=min(cfg['ema_decay'],(1+step)/(10+step))
                for live,avg in [(model,ema),(refiner,ema_refiner)]:
                    for p,z in zip(live.parameters(),avg.parameters()):z.lerp_(p,1-decay)
        except (RuntimeError,FloatingPointError) as exc:
            write(a.output/'failure.json',dict(step=step,city=g.name,error=str(exc),activation=activation));save(a.output/'failure.pt',checkpoint(step-1));raise
        if step%cfg['log_every']==0:
            emit(a.output,dict(stage='training',step=step,city=g.name,paired=paired,loss=float(loss.detach()),geometry=float(geometry.detach()),quality=float(score.detach()),regularizer=float(regularizer.detach()),gradient_norm=float(grad),activation=activation,elapsed_seconds=time.monotonic()-started))
        if step%cfg['eval_every']==0 or step==cfg['steps']:
            last_eval=evaluate(ema,ema_refiner,diffusion,valid,cfg,a.device,a.output/f'eval-{step}',step)
            selection=(sum(r['sampled_curve_crossing_pairs']/r['edge_count'] for r in last_eval['samples'])/len(last_eval['samples']),last_eval['mean_cost'])
            improved=selection<tuple(best)
            if improved:best=selection;save(a.output/'best.pt',checkpoint(step))
            emit(a.output,dict(stage='evaluation',step=step,mean_cost=last_eval['mean_cost'],sampled_curve_crossings=last_eval['crossings'],best=best,improved=improved))
        if step%cfg['save_every']==0 or step==cfg['steps'] or stop[0]:save(a.output/'last.pt',checkpoint(step))
        if stop[0]:emit(a.output,dict(stage='saved_for_resume',step=step));return
    write(a.output/'complete.json',dict(steps=cfg['steps'],best=best,elapsed_seconds=time.monotonic()-started));emit(a.output,dict(stage='complete',steps=cfg['steps']))

if __name__=='__main__':main()
