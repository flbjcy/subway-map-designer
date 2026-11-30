"""Route-scale straightening with balanced cities, matched rollouts and safety-aware selection."""
import argparse,copy,hashlib,json,math,random,signal,time
from pathlib import Path
import torch
from .data import Graph
from .model import GraphDiffusionModel
from .diffusion import Diffusion
from .principles import rich_batch
from .straight import StraightRefiner,straight_cost,audit,selection
from .render import render_comparison
from .train_principles import write,save,emit

def load_records(root,manifest,split):
    return {city:[(Graph.from_dict(json.loads((root/(name+'.json')).read_text())),manifest['paired'][name]) for name in names] for city,names in manifest[split].items()}

def augment(g):
    rotations=[[[1.,0],[0,1]],[[0.,-1],[1,0]],[[-1.,0],[0,-1]],[[0.,1],[-1,0]]]
    matrix=torch.tensor(random.choice(rotations));matrix[0]*=random.choice([-1,1])
    return Graph(g.name,g.ids,g.geo@matrix,g.target@matrix,g.edges,g.routes,g.loops,g.colors)

@torch.no_grad()
def evaluate(model,refiner,diffusion,records,cfg,device,output,step,label='Development network'):
    model.eval();refiner.eval();output.mkdir(parents=True,exist_ok=True);rows=[]
    for city,refs in records.items():
        g,_=refs[0];batch=rich_batch([g],device);batch.pop('target')
        for seed in [4421,4422]:
            raw=diffusion.sample(model,batch,steps=cfg['sample_steps'],seed=seed)
            q=refiner(raw,batch,g);loss,parts=straight_cost(q,g);metrics=audit(q,g)
            row=dict(city=city,seed=seed,cost=float(loss),parts={k:float(v) for k,v in parts.items()},**metrics);rows.append(row)
            if seed==4421:
                data=dict(city=g.name,station_ids=g.ids,positions=q.cpu().tolist(),edges=g.edges.tolist(),routes=g.routes,loops=g.loops,colors=g.colors,step=step,seed=seed,metrics=row)
                write(output/(city+'.json'),data)
                render_comparison(g,q,output/(city+'.png'),subtitle=f'{label} | update {step} | direct station-to-station segments',show_reference=refs[0][1])
    report=dict(step=step,samples=rows,mean_cost=sum(x['cost'] for x in rows)/len(rows),crossings=sum(x['crossings'] for x in rows))
    write(output/'metrics.json',report);return report

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);ap.add_argument('--data',type=Path,required=True);ap.add_argument('--checkpoint',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--device',default='cpu');ap.add_argument('--smoke',action='store_true');ap.add_argument('--resume',action='store_true');a=ap.parse_args()
    cfg=json.loads(a.config.read_text());manifest=json.loads((a.data/'manifest.json').read_text());train=load_records(a.data,manifest,'train');valid=load_records(a.data,manifest,'validation')
    if a.smoke:cfg.update(steps=2,save_every=1,eval_every=2,log_every=1);train={k:train[k] for k in ['nanning','paris']};valid={'bart':valid['bart']}
    assert cfg['rollout_steps']==cfg['sample_steps'],'Training and inference schedules must agree'
    diagnostic_names=[c for c in ['nanning','shenzhen','paris','stuttgart'] if c in train]
    diagnostics={c:train[c] for c in diagnostic_names}
    a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'protocol.json').exists() and not a.resume:raise RuntimeError('Existing run; explicit resume required')
    torch.set_num_threads(4 if a.device=='cuda' else 2);torch.manual_seed(cfg['seed']);random.seed(cfg['seed'])
    digest=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest();assert digest==cfg['initialization_sha256']
    original=torch.load(a.checkpoint,map_location=a.device,weights_only=False);mcfg=dict(original['config']['model'],rich_features=True)
    model=GraphDiffusionModel(**mcfg).to(a.device);missing,unexpected=model.load_state_dict(original['model'],strict=False);assert missing==['rich_embed.weight'] and not unexpected
    refiner=StraightRefiner(**cfg['refiner']).to(a.device);diffusion=Diffusion(original['config']['timesteps'],'clean').to(a.device)
    ema=copy.deepcopy(model).eval().requires_grad_(False);ema_refiner=copy.deepcopy(refiner).eval().requires_grad_(False)
    opt=torch.optim.AdamW([dict(params=model.parameters(),lr=cfg['generator_lr']),dict(params=refiner.parameters(),lr=cfg['refiner_lr'])],weight_decay=cfg['weight_decay'])
    data_hash=hashlib.sha256(b''.join(p.read_bytes() for p in sorted(a.data.glob('*.json')))).hexdigest();code_hash=hashlib.sha256(b''.join(p.read_bytes() for p in sorted(Path(__file__).parent.glob('*.py')))).hexdigest()
    protocol=dict(config=cfg,model=mcfg,training_diagnostics=diagnostic_names,train_cities=sorted(train),train_records=sum(map(len,train.values())),validation_cities=sorted(valid),paired_records=sum(paired for refs in train.values() for _,paired in refs),data_sha256=data_hash,code_sha256=code_hash,initialization_sha256=digest,parameter_count=sum(p.numel() for m in [model,refiner] for p in m.parameters()),device=a.device,smoke=a.smoke,selection='EMA. Per-network crossing/collapse/loop/frame regression gate, then total introduced crossings, worst relative design cost, mean relative cost, relative turn. Initial baseline included. No human-reference development score.')
    start=0;best=None;stop=[False];last_eval=None;baseline=None;diagnostic_baseline=None;city_queue=[];city_updates={c:0 for c in train}
    if a.resume:
        ck=torch.load(a.output/'last.pt',map_location=a.device,weights_only=False);assert ck['protocol']==protocol,'Resume data/code/config changed'
        for name,module in [('model',model),('refiner',refiner),('ema',ema),('ema_refiner',ema_refiner)]:module.load_state_dict(ck[name])
        opt.load_state_dict(ck['optimizer']);start=ck['step'];best=ck['best'];last_eval=ck['evaluation'];baseline=ck['baseline'];diagnostic_baseline=ck['diagnostic_baseline'];city_queue=ck['city_queue'];city_updates=ck['city_updates'];random.setstate(ck['python_rng']);torch.set_rng_state(ck['torch_rng'].cpu())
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
        return dict(step=step,model=model.state_dict(),refiner=refiner.state_dict(),ema=ema.state_dict(),ema_refiner=ema_refiner.state_dict(),optimizer=opt.state_dict(),protocol=protocol,best=best,evaluation=last_eval,baseline=baseline,diagnostic_baseline=diagnostic_baseline,city_queue=city_queue,city_updates=city_updates,python_rng=random.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if a.device=='cuda' else [])
    if start==0:
        last_eval=evaluate(ema,ema_refiner,diffusion,valid,cfg,a.device,a.output/'initial',0)
        baseline=copy.deepcopy(last_eval);best=selection(last_eval,baseline)
        diagnostic_baseline=evaluate(ema,ema_refiner,diffusion,diagnostics,cfg,a.device,a.output/'training-initial',0,'Training diagnostic')
        save(a.output/'best.pt',checkpoint(0));save(a.output/'last.pt',checkpoint(0))
        emit(a.output,dict(stage='start',**protocol,initial_evaluation=last_eval,training_initial=diagnostic_baseline))
    cities=sorted(train)
    for step in range(start+1,cfg['steps']+1):
        model.train();refiner.train();opt.zero_grad(set_to_none=True)
        scale=min(1,step/cfg['warmup'])*(.1+.9*(1+math.cos(math.pi*step/cfg['steps']))/2)
        for group,base in zip(opt.param_groups,[cfg['generator_lr'],cfg['refiner_lr']]):group['lr']=base*scale
        # Safety constraints have full strength from step one. Only aesthetic
        # pressure ramps, preventing early angle snapping from tangling the graph.
        straightness_scale=.25+.75*min(1,step/cfg['straightness_warmup'])
        stats=[]
        try:
            for micro in range(cfg['accumulate']):
                if not city_queue:city_queue=cities.copy();random.shuffle(city_queue)
                city=city_queue.pop();g,paired=random.choice(train[city]);city_updates[city]+=1
                g=augment(g);batch=rich_batch([g],a.device);target=batch.pop('target')
                raw=diffusion.differentiable_sample(model,batch,steps=cfg['rollout_steps'],grad_steps=cfg['grad_steps'],seed=cfg['seed']+step*cfg['accumulate']+micro)
                q=refiner(raw,batch,g);geometry,parts=straight_cost(q,g,straightness_scale)
                regularizer=q.sum()*0
                if paired:
                    t=torch.randint(diffusion.timesteps,(1,),device=a.device);eps=torch.randn_like(target);noisy=diffusion.add_noise(target,t,eps)
                    pred=model(noisy,t,batch);regularizer=(pred-target).square().mean()
                loss=geometry+cfg['reference_regularization']*regularizer
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
                (loss/cfg['accumulate']).backward()
                stats.append(dict(city=city,paired=paired,loss=float(loss.detach()),geometry=float(geometry.detach()),regularizer=float(regularizer.detach()),parts={k:float(v.detach()) for k,v in parts.items()}))
            grad=torch.nn.utils.clip_grad_norm_(parameters,cfg['gradient_clip'],error_if_nonfinite=True);opt.step()
            with torch.no_grad():
                decay=min(cfg['ema_decay'],(1+step)/(10+step))
                for live,avg in [(model,ema),(refiner,ema_refiner)]:
                    for p,z in zip(live.parameters(),avg.parameters()):z.lerp_(p,1-decay)
        except (RuntimeError,FloatingPointError) as exc:
            write(a.output/'failure.json',dict(step=step,city=g.name,error=str(exc),activation=activation));save(a.output/'failure.pt',checkpoint(step-1));raise
        if step%cfg['log_every']==0:
            emit(a.output,dict(stage='training',step=step,graphs=stats,straightness_scale=straightness_scale,gradient_norm=float(grad),activation=activation,minimum_city_exposures=min(city_updates.values()),maximum_city_exposures=max(city_updates.values()),elapsed_seconds=time.monotonic()-started))
        if step%cfg['eval_every']==0 or step==cfg['steps']:
            last_eval=evaluate(ema,ema_refiner,diffusion,valid,cfg,a.device,a.output/f'eval-{step}',step)
            diagnostic=evaluate(ema,ema_refiner,diffusion,diagnostics,cfg,a.device,a.output/f'training-eval-{step}',step,'Training diagnostic')
            rank=selection(last_eval,baseline)
            improved=rank<tuple(best)
            if improved:best=rank;save(a.output/'best.pt',checkpoint(step))
            emit(a.output,dict(stage='evaluation',step=step,mean_cost=last_eval['mean_cost'],crossings=last_eval['crossings'],training_mean_cost=diagnostic['mean_cost'],training_relative_cost=diagnostic['mean_cost']/max(.01,diagnostic_baseline['mean_cost']),validation_relative_cost=last_eval['mean_cost']/max(.01,baseline['mean_cost']),selection=rank,best=best,improved=improved))
        if step%cfg['save_every']==0 or step==cfg['steps'] or stop[0]:save(a.output/'last.pt',checkpoint(step))
        if stop[0]:emit(a.output,dict(stage='saved_for_resume',step=step));return
    write(a.output/'complete.json',dict(steps=cfg['steps'],best=best,elapsed_seconds=time.monotonic()-started));emit(a.output,dict(stage='complete',steps=cfg['steps']))

if __name__=='__main__':main()
