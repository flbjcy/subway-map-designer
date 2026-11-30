"""Gated quality-encoder training and matched three-arm v4 pilot."""
import argparse, collections, hashlib, json, random, time
from pathlib import Path
import torch
import torch.nn.functional as F
from .prepare_v4 import load_bank
from .principles import rich_batch,design_losses,design_cost,layout_features,crossing_count
from .quality import LayoutQuality,preference_pairs
from .model import GraphDiffusionModel
from .diffusion import Diffusion
from .objective import objective,make_input,supervised_loss
from .render import render_comparison

def write(path,data):path.write_text(json.dumps(data,indent=2)+'\n')
def emit(output,row):
    print(json.dumps(row),flush=True)
    with (output/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
def save(path,state):
    tmp=path.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(path)

@torch.no_grad()
def quality_report(model,pairs):
    rows=[]
    for g,a,b,kind,delta in pairs:
        margin=float(model(a,g)-model(b,g));rows.append(dict(city=g.name,kind=kind,margin=margin,correct=margin>0,geometry_degradation=delta))
    cities=sorted({r['city'] for r in rows});kinds=sorted({r['kind'] for r in rows})
    mean=lambda rs:sum(r['correct'] for r in rs)/max(1,len(rs))
    return dict(count=len(rows),accuracy=mean(rows),by_city={c:mean([r for r in rows if r['city']==c]) for c in cities},by_kind={c:mean([r for r in rows if r['kind']==c]) for c in kinds},pairs=rows)

def train_quality(train,validation,cfg,device,output):
    torch.manual_seed(cfg['seed']);random.seed(cfg['seed'])
    model=LayoutQuality(cfg['quality_width']).to(device)
    # Swap corruptions are absent from training and included in the fixed gate.
    pairs=preference_pairs([g for refs in train.values() for g in refs],device,cfg['seed'],repeats=2,kinds=('jitter','crowd','twist'))
    valid=preference_pairs([g for refs in validation.values() for g in refs],device,8821,repeats=4)
    assert len(valid)>=16 and {p[0].name for p in valid}==set(validation)
    untrained=quality_report(model,valid)
    cache=collections.defaultdict(list)
    for g,a,b,kind,delta in pairs:cache[g.name].append((layout_features(a,g),layout_features(b,g)))
    assert set(cache)==set(train),'A training city has no checked quality pairs'
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['quality_lr'],weight_decay=.01)
    cities=sorted(cache)
    for step in range(1,cfg['quality_steps']+1):
        selected=[random.choice(cache[random.choice(cities)]) for _ in range(4)]
        loss=torch.stack([F.softplus(.3+model.score_features(*b)-model.score_features(*a)) for a,b in selected]).mean()
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
        if step%100==0 or step==cfg['quality_steps']:emit(output,dict(stage='quality',step=step,loss=float(loss.detach())))
    model.eval();report=quality_report(model,valid)
    passed=(report['accuracy']>=cfg['quality_min_accuracy'] and min(report['by_city'].values())>=cfg['quality_min_city_accuracy'] and report['by_kind'].get('swap',0)>=.6)
    report.update(passed=passed,untrained_accuracy=untrained['accuracy'],untrained_by_city=untrained['by_city'],gate='Fixed-step checkpoint, two unseen development cities, swap corruption withheld from quality training. Synthetic preference gate is not proof of human preference or generator improvement.',train_pairs=len(pairs),train_cities=cities)
    write(output/'quality-gate.json',report);save(output/'quality.pt',dict(model=model.state_dict(),width=cfg['quality_width'],report=report))
    emit(output,dict(stage='quality_gate',passed=passed,accuracy=report['accuracy'],by_city=report['by_city'],by_kind=report['by_kind']))
    return model.requires_grad_(False),passed

@torch.no_grad()
def evaluate(model,diffusion,quality,bank,cfg,device,directory,step):
    directory.mkdir(parents=True,exist_ok=True);rows=[]
    for city,refs in bank.items():
        g=refs[0];batch=rich_batch([g],device);batch.pop('target')
        for seed in [4421,4422]:
            p=diffusion.sample(model,batch,steps=cfg['sample_steps'],seed=seed)[0]
            parts=design_losses(p,g)
            row=dict(city=city,seed=seed,design_cost=float(design_cost(p,g)),crossings=crossing_count(p,g),quality_score=float(quality(p,g)),parts={k:float(v) for k,v in parts.items()})
            rows.append(row)
            if seed==4421:
                render_comparison(g,p,directory/(city+'.png'),subtitle=f'Unseen development city | v4 pilot update {step}')
                write(directory/(city+'.json'),dict(city=city,seed=seed,positions=p.cpu().tolist(),station_ids=g.ids,edges=g.edges.tolist(),routes=g.routes,metrics=row))
    report=dict(step=step,samples=rows,mean_design_cost=sum(r['design_cost'] for r in rows)/len(rows),total_crossings=sum(r['crossings'] for r in rows))
    write(directory/'metrics.json',report);return report

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);ap.add_argument('--data',type=Path,required=True);ap.add_argument('--checkpoint',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--device',default='cpu');ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
    cfg=json.loads(a.config.read_text());a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'protocol.json').exists():raise RuntimeError('Existing pilot; use a fresh directory, no silent restart')
    digest=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest();assert digest==cfg['checkpoint_sha256']
    torch.set_num_threads(4 if a.device=='cuda' else 2)
    train=load_bank(a.data,'train');validation=load_bank(a.data,'validation');assert not set(train)&set(validation)
    state=torch.load(a.checkpoint,map_location=a.device,weights_only=False)
    if a.smoke:
        cfg.update(quality_steps=3,steps_per_arm=2,eval_every=2,rollout_steps=3,grad_steps=2,sample_steps=3,log_every=1)
        train={k:train[k] for k in ['wuhu','nanning']}
    code_hash=hashlib.sha256(b''.join(p.read_bytes() for p in sorted(Path(__file__).parent.glob('*.py')))).hexdigest()
    data_hash=hashlib.sha256(b''.join(p.read_bytes() for p in sorted(a.data.glob('*.json')))).hexdigest()
    protocol=dict(config=cfg,checkpoint_step=state['step'],checkpoint_sha256=digest,code_sha256=code_hash,data_sha256=data_hash,train_cities=sorted(train),validation_cities=sorted(validation),smoke=a.smoke,device=a.device,torch=torch.__version__,geometry_crossing_policy='Exempt only pairs crossing in input geography; heuristic, no universal zero-crossing guarantee',selection='Lowest mean explicit design cost on both development cities and two fixed seeds. Report crossings separately. No reference RMSE selection.')
    write(a.output/'protocol.json',protocol)
    quality,passed=train_quality(train,validation,cfg,a.device,a.output)
    modelcfg=dict(state['config']['model'],rich_features=True)
    arms=cfg['arms'] if passed or a.smoke else [x for x in cfg['arms'] if x!='learned_quality']
    results={};started=time.monotonic()
    for arm in arms:
        torch.manual_seed(cfg['seed']);random.seed(cfg['seed'])
        model=GraphDiffusionModel(**modelcfg).to(a.device)
        missing,unexpected=model.load_state_dict(state['model'],strict=False)
        assert missing==['rich_embed.weight'] and not unexpected
        diffusion=Diffusion(state['config']['timesteps'],'clean').to(a.device)
        optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=.01)
        root=a.output/arm;root.mkdir();best=float('inf')
        activation={}
        def monitor(name):
            def hook(module,inputs,value):
                rms=float(value.detach().square().mean().sqrt());activation[name]=rms
                if not torch.isfinite(value).all() or rms>50:raise FloatingPointError(f'{name} RMS {rms}')
            return hook
        handles=[model.encoder_norm.register_forward_hook(monitor('encoder')),model.denoiser[-1].register_forward_hook(monitor('denoiser'))]
        initial=evaluate(model,diffusion,quality,validation,cfg,a.device,root/'initial',0)
        emit(a.output,dict(stage='arm_start',arm=arm,initial=initial))
        for step in range(1,cfg['steps_per_arm']+1):
            g=random.choice(train[random.choice(sorted(train))]);batch=rich_batch([g],a.device)
            model.train();t=torch.randint(diffusion.timesteps,(1,),device=a.device);eps=torch.randn_like(batch['target']);noisy,t=make_input(diffusion,batch,t,eps)
            prediction=model(noisy,t,batch)
            if arm=='supervised':
                loss,terms=objective(prediction,noisy,eps,t,batch,[g],diffusion,state['config'],1000+step);geometry=loss.detach()*0;score=geometry
            else:
                regularizer=supervised_loss(prediction,batch['target'],batch['valid'])
                inputs={k:v for k,v in batch.items() if k!='target'}
                generated=diffusion.differentiable_sample(model,inputs,steps=cfg['rollout_steps'],seed=cfg['seed']+step,grad_steps=cfg['grad_steps'])[0]
                geometry=design_cost(generated,g);score=quality(generated,g) if arm=='learned_quality' else geometry*0
                loss=geometry-cfg['quality_weight']*score+cfg['regularization_weight']*regularizer
            if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss {arm} step {step}')
            optimizer.zero_grad(set_to_none=True);loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'],error_if_nonfinite=True);optimizer.step()
            if step%cfg['log_every']==0:
                emit(a.output,dict(stage='generator',arm=arm,step=step,city=g.name,loss=float(loss.detach()),design_loss=float(geometry.detach()),learned_score=float(score.detach()),gradient_norm=float(grad),activation_rms=activation,elapsed_seconds=time.monotonic()-started))
            if step%cfg['eval_every']==0 or step==cfg['steps_per_arm']:
                report=evaluate(model,diffusion,quality,validation,cfg,a.device,root/f'eval-{step}',step)
                ck=dict(step=step,model=model.state_dict(),optimizer=optimizer.state_dict(),config=dict(model=modelcfg,timesteps=diffusion.timesteps,prediction_type='clean'),protocol=protocol,arm=arm,evaluation=report)
                save(root/'last.pt',ck)
                if report['mean_design_cost']<best:best=report['mean_design_cost'];save(root/'best.pt',ck)
                results[arm]=dict(final=report,best_mean_design_cost=best,initial=initial)
                emit(a.output,dict(stage='evaluation',arm=arm,step=step,mean_design_cost=report['mean_design_cost'],total_crossings=report['total_crossings']))
        for handle in handles:handle.remove()
        del model,optimizer
        if a.device=='cuda':torch.cuda.empty_cache()
    write(a.output/'summary.json',dict(quality_gate_passed=passed,smoke=a.smoke,results=results,skipped_learned_quality=not passed and not a.smoke))
    emit(a.output,dict(stage='complete',elapsed_seconds=time.monotonic()-started))

if __name__=='__main__':main()
