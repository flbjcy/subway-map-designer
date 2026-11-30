"""Training, fixed-noise validation, DDIM samples, and atomic checkpoints."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path
import torch
from .data import collate,load_split
from .diffusion import Diffusion
from .evaluate import metrics
from .losses import geometric_losses,weighted_geometry,noise_loss,DEFAULT_WEIGHTS
from .model import GraphDiffusionModel
from .render import render_comparison
from .synthetic import examples
from .objective import objective,make_input,supervised_loss
from .optimizers import make_optimizer,optimizer_step,framework_hash,training_rng

@torch.no_grad()
def fixed_noise_validation(model,diffusion,graphs,device):
    previous=model.training;model.eval();values=[]
    gen=torch.Generator(device=device).manual_seed(991)
    for graph in graphs:
        batch=collate([graph],device)
        for fraction in [.05,.25,.50,.75,.95]:
            t=torch.tensor([int(fraction*(diffusion.timesteps-1))],device=device)
            eps=torch.randn(batch['target'].shape,device=device,generator=gen)
            x,t=make_input(diffusion,batch,t,eps)
            prediction=model(x,t,batch)
            values.append(float(noise_loss(prediction,eps,batch['valid']) if diffusion.prediction_type=='epsilon' else supervised_loss(prediction,batch['target'],batch['valid'])))
    model.train(previous)
    return sum(values)/len(values)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--data',type=Path)
    parser.add_argument('--synthetic',action='store_true')
    parser.add_argument('--single',action='store_true',help='Diagnostic overfit on one training graph, NOT held-out validation')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--steps',type=int)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();cfg=json.loads(args.config.read_text())
    if args.steps is not None:cfg['steps']=args.steps
    device=torch.device(args.device)
    code_hash=hashlib.sha256(b''.join(p.read_bytes() for p in sorted(Path(__file__).parent.glob('*.py')))).hexdigest()
    if cfg.get('opal'):
        code_hash=hashlib.sha256((code_hash+framework_hash()).encode()).hexdigest()
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
    torch.set_num_threads(cfg.get('cpu_threads',2))
    seed=cfg['seed'];random.seed(seed);torch.manual_seed(seed)
    if device.type=='cuda':torch.cuda.manual_seed_all(seed)
    if args.synthetic:
        all_graphs=examples()
        train=all_graphs[:1] if args.single else all_graphs
        validation=train
        data_hash=hashlib.sha256(json.dumps([g.as_dict() for g in train],sort_keys=True).encode()).hexdigest()
        split_kind='training_graph_diagnostic_only'
    else:
        if args.data is None:parser.error('--data is required without --synthetic')
        train=load_split(args.data,'train');validation=load_split(args.data,'validation')
        # Include the actual prepared graphs, not just their source manifest.
        data_hash=hashlib.sha256((args.data/'split.json').read_bytes()+
            json.dumps([g.as_dict() for g in train+validation],sort_keys=True).encode()).hexdigest()
        manifest=json.loads((args.data/'split.json').read_text())
        split_kind=manifest.get('evaluation_kind','held_out_development_cities')
        if split_kind=='held_out_development_cities':
            assert not ({g.name for g in train}&{g.name for g in validation}), 'Evaluation cities overlap training'
    output=args.output;output.mkdir(parents=True,exist_ok=True)
    checkpoint=output/'last.pt'
    if checkpoint.exists() and not args.resume:raise RuntimeError('Existing run; use --resume or a new output directory')
    model=GraphDiffusionModel(**cfg['model']).to(device);diffusion=Diffusion(cfg['timesteps'],cfg.get('prediction_type','epsilon')).to(device)
    optimizer=make_optimizer(model,cfg,output)
    start=0;best_validation=float('inf');best_layout=None
    if args.resume:
        state=torch.load(checkpoint,map_location=device,weights_only=False)
        assert state['data_hash']==data_hash and state['config']==cfg,'Resume configuration/data differs'
        assert state.get('code_hash')==code_hash,'Resume source code differs'
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);start=state['step']
        best_validation=state.get('best_validation',float('inf'));best_layout=state.get('best_layout')
        random.setstate(state['python_rng']);torch.set_rng_state(state['torch_rng'].cpu())
        if device.type=='cuda':torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda_rng']])
    environment=dict(torch=torch.__version__,device=str(device),cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,parameter_counts=model.parameter_counts(),
        data_hash=data_hash,code_hash=code_hash,train_cities=[g.name for g in train],validation_cities=[g.name for g in validation],validation_kind=split_kind,
        optimizer='OPAL' if cfg.get('opal') else 'AdamW',
        opal_framework_hash=framework_hash() if cfg.get('opal') else None,
        agent_model='gpt-6-astra' if cfg.get('opal',{}).get('backend','codex')=='codex' and cfg.get('opal') else None)
    (output/'config.json').write_text(json.dumps(cfg,indent=2));(output/'environment.json').write_text(json.dumps(environment,indent=2))
    initial=fixed_noise_validation(model,diffusion,validation,device)
    print(json.dumps(dict(event='start',**environment,initial_prediction_mse=initial)),flush=True)
    started=time.monotonic();history=[];activation_stats={}
    def monitor(name):
        def hook(module,inputs,value):
            if not model.training:return
            rms=float(value.detach().square().mean().sqrt())
            activation_stats[name]=rms
            limit=cfg.get('activation_rms_limit')
            if limit is not None and (not torch.isfinite(value).all() or rms>limit):
                raise FloatingPointError(f'{name} activation RMS {rms} exceeds {limit}')
        return hook
    if cfg.get('activation_rms_limit') is not None:
        model.encoder_norm.register_forward_hook(monitor('encoder_rms'))
        model.denoiser[-1].register_forward_hook(monitor('last_denoiser_rms'))
    for step in range(start+1,cfg['steps']+1):
        model.train();graphs=random.choices(train,k=cfg['batch_size']);batch=collate(graphs,device)
        t=torch.randint(diffusion.timesteps,(len(graphs),),device=device)
        eps=torch.randn_like(batch['target']);noisy,t=make_input(diffusion,batch,t,eps)
        try:
            prediction=model(noisy,t,batch)
            total,terms=objective(prediction,noisy,eps,t,batch,graphs,diffusion,cfg,step)
            denoise=terms['primary'];geometry=terms['geometry'];ramp=terms['geometry_ramp'];parts_acc=terms['geometry_parts']
            if not torch.isfinite(total):raise FloatingPointError(f'Nonfinite loss at step {step}')
            optimizer.zero_grad(set_to_none=True);total.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.get('gradient_clip',1.0),error_if_nonfinite=True)
        except (FloatingPointError,RuntimeError) as error:
            failure=dict(step=step,cities=[g.name for g in graphs],error=str(error),activation_stats=activation_stats)
            (output/'failure.json').write_text(json.dumps(failure,indent=2))
            torch.save(dict(batch=batch,t=t,eps=eps,noisy=noisy,model=model.state_dict(),config=cfg),output/'failure-batch.pt')
            raise
        optimizer_step(optimizer,total,opal=bool(cfg.get('opal')))
        history.append(float(denoise.detach()))
        if step%cfg.get('log_every',50)==0:
            row=dict(step=step,prediction_loss=sum(history)/len(history),edge_vector_loss=float(terms['edge_vector'].detach()),geometry=float(geometry.detach()),geometry_ramp=ramp,
                     gradient_norm=float(grad),activation_stats=dict(activation_stats),elapsed_seconds=time.monotonic()-started,geometry_parts=parts_acc)
            print(json.dumps(row),flush=True)
            with (output/'training.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            history=[]
        if step%cfg.get('eval_every',500)==0 or step==cfg['steps']:
            val=fixed_noise_validation(model,diffusion,validation,device)
            improved=val<best_validation
            if improved:best_validation=val
            state=dict(step=step,model=model.state_dict(),optimizer=optimizer.state_dict(),config=cfg,data_hash=data_hash,code_hash=code_hash,
                       best_validation=best_validation,best_layout=best_layout,
                       python_rng=random.getstate(),torch_rng=torch.get_rng_state(),
                       cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else [])
            tmp=output/'checkpoint.tmp';torch.save(state,tmp);tmp.replace(checkpoint)
            if improved:
                tmp=output/'best.tmp';torch.save(state,tmp);tmp.replace(output/'best.pt')
            report=dict(step=step,prediction_mse=val,prediction_type=diffusion.prediction_type,initial_prediction_mse=initial,validation_kind=split_kind,samples=[])
            for j,g in enumerate(validation[:cfg.get('sample_cities',2)]):
                # Fixed sample seeds; no selection of a visually favorable seed.
                result=diffusion.sample(model,collate([g],device),steps=cfg['sample_steps'],seed=seed+j)[0,:len(g.ids)]
                report['samples'].append(dict(city=g.name,generated=metrics(result,g),geographic_baseline=metrics(g.geo,g),reference=metrics(g.target,g)))
                sample=dict(city=g.name,seed=seed+j,station_ids=g.ids,positions=result.cpu().tolist(),edges=g.edges.tolist(),routes=g.routes,loops=g.loops)
                (output/f'{g.name}-sample.json').write_text(json.dumps(sample,indent=2))
                render_comparison(g,result,output/f'{g.name}-comparison.png',subtitle=split_kind.replace('_',' '))
            if report['samples']:
                # Lexicographic selection prioritizes introduced crossings, then
                # reference placement. All45 monitoring is explicitly training-only.
                score=(sum(r['generated']['introduced_crossings']/max(1,r['generated']['edge_count']) for r in report['samples'])/len(report['samples']),
                       sum(r['generated']['coordinate_rmse'] for r in report['samples'])/len(report['samples']))
                report['layout_selection_score']=score
                if best_layout is None or score<tuple(best_layout):
                    best_layout=score;state['best_layout']=score
                    tmp=output/'best-layout.tmp';torch.save(state,tmp);tmp.replace(output/'best-layout.pt')
                state['best_layout']=best_layout
                tmp=output/'checkpoint.tmp';torch.save(state,tmp);tmp.replace(checkpoint)
            (output/f'evaluation-{step}.json').write_text(json.dumps(report,indent=2))
            print(json.dumps(dict(event='evaluation',step=step,prediction_mse=val)),flush=True)
    if cfg.get('opal'):optimizer.close()
    print(json.dumps(dict(event='complete',steps=cfg['steps'],elapsed_seconds=time.monotonic()-started)),flush=True)

if __name__=='__main__':main()
