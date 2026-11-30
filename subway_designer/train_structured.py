"""Fresh conditional human-prior diffusion plus shared-corridor geometry training."""
import argparse,copy,hashlib,json,math,random,signal,time,traceback
from pathlib import Path
import torch
import torch.nn.functional as F
from .data import Graph
from .model import GraphDiffusionModel
from .diffusion import Diffusion
from .principles import rich_batch
from .structured import CorridorHeads,decode,turn_labels,structured_cost,audit
from .straight import selection
from .train_principles import write,save,emit
from .train_scratch import augment
from .curate_humans import DEV,RESERVED,group

class LayoutIntegrityError(RuntimeError):
    """Identity, shared-endpoint or finite-value corruption; never auto-retry."""

def layout_record(g,layout,row,step):
    return dict(city=g.name,step=step,station_ids=g.ids,positions=layout['positions'].cpu().tolist(),edges=g.edges.tolist(),routes=g.routes,loops=g.loops,colors=g.colors,edge_paths={f'{a},{b}':p.cpu().tolist() for (a,b),p in layout['edge_paths'].items()},metrics=row)

def check_evaluation(g,layout,row,out,step):
    """Quality warnings remain measurable; structural corruption stops safely."""
    hard=all(row[k] for k in ['stations_preserved','edges_preserved','endpoints_preserved','finite_geometry']) and math.isfinite(row['cost'])
    if not hard or not row['angle_quality_pass']:
        write(out/f"diagnostic-{g.name}-{row['seed']}.json",layout_record(g,layout,row,step))
    if not hard:
        raise LayoutIntegrityError(f"Invalid layout for {g.name}, seed {row['seed']}; diagnostics saved in {out}")
    return row['angle_quality_pass']

def load(root,m,bank):
    records={}
    for city,keys in m[bank].items():
        records[city]=[]
        for key in keys:
            path=root/(key+'.json');assert hashlib.sha256(path.read_bytes()).hexdigest()==m['records'][key]['sha256'],'Dataset changed after quality freeze'
            d=json.loads(path.read_text());g=Graph.from_dict(d);records[city].append((g,m['records'][key]))
    return records

def human_condition(g,paired):
    """Unpaired archival layouts are design priors, never invented real-world pairs."""
    q=g.target
    if paired and random.random()<.5:geo=g.geo.clone()
    else:
        # Smooth global deformation, local displacement, and varied aspect ratio.
        coeff=torch.randn(5,2)*.12
        basis=torch.stack([q[:,0],q[:,1],q[:,0]*q[:,1],torch.sin(2*q[:,0]),torch.sin(2*q[:,1])],-1)
        geo=q+basis@coeff+.015*torch.randn_like(q)
        geo=geo-geo.mean(0);geo=geo/geo.abs().amax().clamp_min(.1)*.85
    if random.random()<.15:geo=torch.zeros_like(geo)
    return Graph(g.name,g.ids,geo,q,g.edges,g.routes,g.loops,g.colors)

def human_loss(model,heads,diffusion,g,meta,device,step,spacing=None):
    # Conditioning dropout/deformation must never replace the geometry reference.
    g=augment(g);condition=human_condition(g,meta['paired'])
    batch=rich_batch([condition],device);target=batch.pop('target')
    t=torch.randint(0,diffusion.timesteps,(1,),device=device);noisy=diffusion.add_noise(target,t,torch.randn_like(target));prediction=model(noisy,t,batch)
    denoise=F.mse_loss(prediction,target);values=heads(prediction,batch);labels,mask=turn_labels(g,device)
    turn=F.binary_cross_entropy_with_logits(values['turn'][mask],labels[mask],pos_weight=labels.new_tensor(2.)) if mask.any() else prediction.sum()*0
    # Decoder learns both clean structural choices and its own imperfect predictions.
    teacher=labels if random.random()<max(.25,1-step/10000) else None
    layout=decode(g,values,teacher=teacher);geometry,parts=structured_cost(layout,g,values,spacing=spacing)
    loss=denoise+.15*turn+.10*layout['corner_supervision']+.04*geometry
    return loss,dict(denoising=float(denoise.detach()),turn_classification=float(turn.detach()),decoder_geometry=float(geometry.detach()),geometry_parts={k:float(v.detach()) for k,v in parts.items()},conditioning_dropped=bool((condition.geo==0).all()),kind=meta['kind'],city=g.name)

def render(g,layout,path,title):
    from PIL import Image,ImageDraw,ImageFont
    im=Image.new('RGB',(1600,850),'white');dr=ImageDraw.Draw(im)
    try:font=ImageFont.truetype('DejaVuSans.ttf',24);small=ImageFont.truetype('DejaVuSans.ttf',16)
    except OSError:font=ImageFont.load_default();small=font
    dr.text((24,18),title,fill='#17212b',font=font)
    for panel,label in [(0,'Geographic input'),(1,'Structured model output')]:
        dr.text((panel*800+24,60),label,fill='#465869',font=small)
        def pos(v):return (panel*800+400+float(v[0])*370,455-float(v[1])*370)
        for seq,color,loop in zip(g.routes,g.colors,g.loops):
            pairs=list(zip(seq,seq[1:]))
            if loop and seq[-1]!=seq[0]:pairs.append((seq[-1],seq[0]))
            for a,b in pairs:
                points=[g.geo[a],g.geo[b]] if panel==0 else layout['edge_paths'][tuple(sorted((a,b)))].detach().cpu()
                try:dr.line([pos(p) for p in points],fill=color,width=3)
                except ValueError:dr.line([pos(p) for p in points],fill='#607d8b',width=3)
        xy=g.geo if panel==0 else layout['positions'].detach().cpu()
        for p in xy:
            x,y=pos(p);dr.ellipse((x-2,y-2,x+2,y+2),fill='white',outline='#343434')
    im.save(path)

@torch.no_grad()
def evaluate(model,heads,diffusion,records,cfg,device,out,step):
    model.eval();heads.eval();out.mkdir(parents=True,exist_ok=True);rows=[]
    for city,refs in records.items():
        g,_=refs[0];batch=rich_batch([g],device);batch.pop('target')
        for seed in [4421,4422]:
            prediction=diffusion.sample(model,batch,steps=cfg['sample_steps'],seed=seed);values=heads(prediction,batch);layout=decode(g,values);loss,parts=structured_cost(layout,g,values,spacing=cfg.get('map_spacing'))
            row=dict(city=city,seed=seed,cost=float(loss),base_cost=float(parts.get('base_cost',loss)),spacing_cost=float(parts.get('map_spacing_cost',0.)),**audit(layout,g,spacing=cfg.get('map_spacing')));rows.append(row)
            check_evaluation(g,layout,row,out,step)
            if seed==4421:
                write(out/(city+'.json'),layout_record(g,layout,row,step))
                render(g,layout,out/(city+'.png'),f'{city} | update {step} | shared route sections')
    report=dict(step=step,samples=rows,mean_cost=sum(r['cost'] for r in rows)/len(rows),mean_base_cost=sum(r['base_cost'] for r in rows)/len(rows),mean_spacing_cost=sum(r['spacing_cost'] for r in rows)/len(rows),crossings=sum(r['crossings'] for r in rows),angle_quality_pass=all(r['angle_quality_pass'] for r in rows),angle_warning_count=sum(not r['angle_quality_pass'] for r in rows));write(out/'metrics.json',report);return report

@torch.no_grad()
def evaluate_prior(model,diffusion,records,device):
    """Fixed corruptions/noise; city means prevent crops from inflating sample count."""
    previous=model.training;model.eval();python_state=random.getstate();rows=[]
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device=='cuda' else []):
            for city,refs in records.items():
                losses=[]
                for i,(g,meta) in enumerate(refs):
                    random.seed(6801+i);torch.manual_seed(6801+i)
                    conditioned=human_condition(g,meta['paired']);batch=rich_batch([conditioned],device);target=batch.pop('target')
                    for tvalue in [100,500,900]:
                        t=torch.tensor([tvalue],device=device);noisy=diffusion.add_noise(target,t,torch.randn_like(target))
                        losses.append(float(F.mse_loss(model(noisy,t,batch),target)))
                rows.append(dict(city=city,denoising_mse=sum(losses)/len(losses),references=len(refs)))
        return dict(cities=rows,mean_city_mse=sum(r['denoising_mse'] for r in rows)/len(rows))
    finally:random.setstate(python_state);model.train(previous)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);ap.add_argument('--data',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--device',default='cpu');ap.add_argument('--integration',action='store_true');ap.add_argument('--resume',action='store_true');ap.add_argument('--stop-after',type=int);a=ap.parse_args()
    cfg=json.loads(a.config.read_text());m=json.loads((a.data/'manifest.json').read_text());assert m['launch_ready']
    human=load(a.data,m,'train');geo=load(a.data,m,'geographic_train');valid=load(a.data,m,'geographic_validation');human_valid=load(a.data,m,'validation')
    assert not (set(human)|set(geo))&(DEV|RESERVED|set(valid)|set(human_valid))
    if a.integration:
        cfg.update(steps=3,save_every=1,eval_every=3,log_every=1)
        human={k:human[k] for k in ['suzhou','mumbai','lisbon']};geo={k:geo[k] for k in ['shenzhen','paris'] if k in geo}
        if not geo:raise RuntimeError('Integration needs a full geographic network')
        valid={'bart':valid['bart']} if 'bart' in valid else {'sanfrancisco':valid['sanfrancisco']}
    assert cfg['initialization']=='from_scratch' and cfg['sample_steps']==cfg['rollout_steps']
    torch.set_num_threads(4 if a.device=='cuda' else 2);random.seed(cfg['seed']);torch.manual_seed(cfg['seed'])
    model=GraphDiffusionModel(**cfg['model']).to(a.device);heads=CorridorHeads(**cfg['heads']).to(a.device);diffusion=Diffusion(cfg['timesteps'],'clean').to(a.device)
    ema=copy.deepcopy(model).eval().requires_grad_(False);ema_heads=copy.deepcopy(heads).eval().requires_grad_(False)
    params=list(model.parameters())+list(heads.parameters());opt=torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'protocol.json').exists() and not a.resume:raise RuntimeError('Existing output requires explicit own-run resume')
    data_hash=hashlib.sha256((a.data/'manifest.json').read_bytes()).hexdigest();code_hash=hashlib.sha256(b''.join(p.read_bytes() for p in sorted(Path(__file__).parent.glob('*.py')))).hexdigest()
    protocol=dict(config=cfg,data_sha256=data_hash,code_sha256=code_hash,parameter_count=sum(p.numel() for p in params),initialization='from_scratch',device=a.device,integration=a.integration,
      human_train_cities=sorted(human),geographic_train_cities=sorted(geo),validation_cities=sorted(valid),human_validation_cities=sorted(human_valid),
      method='Conditional clean-layout denoising on curated human whole maps/motifs plus full-network geometry rollouts. Discrete learned station anchors; shared octilinear corridors; ordered bounded station gaps. No pretrained checkpoint and no frozen quality critic.',
      limitations='New experimental architecture. Exact path angles and identity preservation do not guarantee collision-free layouts. Historical unpaired maps use synthetic deformation, not claimed real geography.')
    protocol['map_spacing']=cfg.get('map_spacing')
    start=0;best=None;baseline=None;last_eval=None;queues={'geo':[],'full':[],'motif':[]};exposures={k:0 for k in geo};stop=[False];evaluation_pending=False
    if a.resume:
        ck=torch.load(a.output/'last.pt',map_location=a.device,weights_only=False);assert ck['protocol']==protocol,'Immutable resume mismatch'
        for name,module in [('model',model),('heads',heads),('ema',ema),('ema_heads',ema_heads)]:module.load_state_dict(ck[name])
        opt.load_state_dict(ck['optimizer']);start=ck['step'];best=ck['best'];baseline=ck['baseline'];last_eval=ck['evaluation'];queues=ck['queues'];exposures=ck['exposures'];evaluation_pending=ck.get('evaluation_pending',False);random.setstate(ck['python_rng']);torch.set_rng_state(ck['torch_rng'].cpu())
        if a.device=='cuda':torch.cuda.set_rng_state_all([x.cpu() for x in ck['cuda_rng']])
    write(a.output/'protocol.json',protocol);signal.signal(signal.SIGUSR1,lambda *_:stop.__setitem__(0,True));signal.signal(signal.SIGTERM,lambda *_:stop.__setitem__(0,True));started=time.monotonic()
    pools={kind:{city:[r for r in refs if (r[1]['kind']=='full_network')==(kind=='full')] for city,refs in human.items()} for kind in ['full','motif']}
    pools={kind:{c:rs for c,rs in bank.items() if rs} for kind,bank in pools.items()};pools['geo']=geo
    def choose(kind):
        if not pools[kind]:kind='full'
        if not queues[kind]:queues[kind]=sorted(pools[kind]);random.shuffle(queues[kind])
        city=queues[kind].pop();return random.choice(pools[kind][city])
    def checkpoint(step):
        return dict(step=step,protocol=protocol,model=model.state_dict(),heads=heads.state_dict(),ema=ema.state_dict(),ema_heads=ema_heads.state_dict(),optimizer=opt.state_dict(),baseline=baseline,evaluation=last_eval,best=best,evaluation_pending=evaluation_pending,queues=queues,exposures=exposures,python_rng=random.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if a.device=='cuda' else [])
    last_saved_step=start;last_completed_step=start;phase='initialization';step=start
    def save_last(step):
        nonlocal last_saved_step
        save(a.output/'last.pt',checkpoint(step));last_saved_step=step
        write(a.output/'status.json',dict(state='running',step=step,last_checkpoint_step=step,evaluation_pending=evaluation_pending))
    def evaluate_step(step):
        nonlocal last_eval,best,evaluation_pending,phase
        phase='evaluation';evaluation_pending=True;save_last(step)
        last_eval=evaluate(ema,ema_heads,diffusion,valid,cfg,a.device,a.output/f'eval-{step}',step);rank=selection(last_eval,baseline)
        last_eval['human_prior']=evaluate_prior(ema,diffusion,human_valid,a.device)
        prior_ok=last_eval['human_prior']['mean_city_mse']<=max(.03,1.25*baseline['human_prior']['mean_city_mse'])
        write(a.output/f'eval-{step}'/'metrics.json',last_eval);evaluation_pending=False
        if prior_ok and last_eval['angle_quality_pass'] and rank<tuple(best):best=rank;save(a.output/'best.pt',checkpoint(step))
        emit(a.output,dict(stage='evaluation',step=step,mean_cost=last_eval['mean_cost'],mean_base_cost=last_eval['mean_base_cost'],mean_spacing_cost=last_eval['mean_spacing_cost'],crossings=last_eval['crossings'],angle_warning_count=last_eval['angle_warning_count'],selection=rank,best=best))
        save_last(step);phase='training'
    try:
        if start==0:
            baseline=evaluate(ema,ema_heads,diffusion,valid,cfg,a.device,a.output/'initial',0);last_eval=baseline;best=selection(baseline,baseline)
            baseline['human_prior']=evaluate_prior(ema,diffusion,human_valid,a.device);write(a.output/'initial'/'metrics.json',baseline)
            save_last(0);save(a.output/'best.pt',checkpoint(0));emit(a.output,dict(stage='start',**protocol))
        if evaluation_pending:evaluate_step(start)
        for step in range(start+1,cfg['steps']+1):
            phase='training'
            model.train();heads.train();opt.zero_grad(set_to_none=True)
            lr=cfg['lr']*min(1,step/cfg['warmup'])*(.15+.85*(1+math.cos(math.pi*step/cfg['steps']))/2)
            for pg in opt.param_groups:pg['lr']=lr
            hg,hm=choose('full' if random.random()<.6 else 'motif')
            if a.integration:
                city,kind=[('suzhou','full_network'),('mumbai','local_induced_motif'),('lisbon','full_network')][(step-1)%3]
                hg,hm=next(r for r in human[city] if r[1]['kind']==kind)
            prior,prior_stats=human_loss(model,heads,diffusion,hg,hm,a.device,step,spacing=cfg.get('map_spacing'));prior.backward()
            g,_=choose('geo');exposures[g.name]+=1;g=augment(g);batch=rich_batch([g],a.device);batch.pop('target')
            prediction=diffusion.differentiable_sample(model,batch,steps=cfg['rollout_steps'],grad_steps=cfg['grad_steps'],seed=cfg['seed']+step)
            values=heads(prediction,batch);layout=decode(g,values);geometry,parts=structured_cost(layout,g,values,spacing=cfg.get('map_spacing'))
            weight=cfg['geometry_weight']*(.1+.9*min(1,step/cfg['geometry_warmup']));(weight*geometry).backward()
            if not torch.isfinite(prior+geometry):raise FloatingPointError('Nonfinite objective')
            grad=torch.nn.utils.clip_grad_norm_(params,cfg['gradient_clip'],error_if_nonfinite=True);opt.step()
            with torch.no_grad():
                decay=min(cfg['ema_decay'],(1+step)/(10+step))
                for live,avg in [(model,ema),(heads,ema_heads)]:
                    for p,z in zip(live.parameters(),avg.parameters()):z.lerp_(p,1-decay)
            last_completed_step=step
            if step%cfg['log_every']==0:
                emit(a.output,dict(stage='training',step=step,human=prior_stats,prior_loss=float(prior.detach()),geographic_city=g.name,geometry=float(geometry.detach()),base_geometry=float(parts.get('base_cost',geometry).detach()),spacing_geometry=float(parts['map_spacing_cost'].detach()) if 'map_spacing_cost' in parts else 0.,geometry_weight=weight,gradient_norm=float(grad),minimum_geo_exposures=min(exposures.values()),maximum_geo_exposures=max(exposures.values()),elapsed_seconds=time.monotonic()-started))
            if a.stop_after is not None and step>=a.stop_after:stop[0]=True
            if stop[0]:
                evaluation_pending=step%cfg['eval_every']==0 or step==cfg['steps'];save_last(step)
                emit(a.output,dict(stage='saved_for_resume',step=step));write(a.output/'status.json',dict(state='checkpointed_stop',step=step));return
            if step%cfg['eval_every']==0 or step==cfg['steps']:evaluate_step(step)
            elif step%cfg['save_every']==0:save_last(step)
        write(a.output/'complete.json',dict(steps=cfg['steps'],elapsed_seconds=time.monotonic()-started));emit(a.output,dict(stage='complete',steps=cfg['steps']))
        write(a.output/'status.json',dict(state='complete',step=cfg['steps']))
    except Exception as error:
        # Never overwrite a valid checkpoint with a partially applied optimizer step.
        emergency_error=None
        if phase=='training' and last_completed_step==step and step>last_saved_step:
            try:
                if all(torch.isfinite(p).all() for p in params):save_last(step)
            except Exception as saving_error:emergency_error=repr(saving_error)
        retryable=isinstance(error,OSError) and getattr(error,'errno',None) in {5,110,116}
        report=dict(state='failed_safely',step=step,last_completed_step=last_completed_step,last_checkpoint_step=last_saved_step,phase=phase,error_type=type(error).__name__,message=str(error),retryable=retryable,emergency_save_error=emergency_error,traceback=traceback.format_exc())
        write(a.output/'failure.json',report);write(a.output/'status.json',report)
        emit(a.output,dict(stage='failed_safely',step=step,last_checkpoint_step=last_saved_step,error_type=type(error).__name__,retryable=retryable))
        raise

if __name__=='__main__':main()
