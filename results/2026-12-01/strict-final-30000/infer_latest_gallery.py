"""Frozen v10 final checkpoints on the existing gallery inputs; no training."""
import argparse,hashlib,json,time,traceback
from pathlib import Path
import torch
import subway_designer
from subway_designer.data import Graph
from subway_designer.model import GraphDiffusionModel
from subway_designer.diffusion import Diffusion
from subway_designer.principles import rich_batch
from subway_designer import design_v11 as design
from subway_designer import structured as S
from gallery_topology_repair import topology as repaired_topology
from subway_designer.train_design import layout_record,check_evaluation
from subway_designer.bundles import stroke_paths
ap=argparse.ArgumentParser();ap.add_argument('--task',type=int,required=True);a=ap.parse_args()
root=Path(__file__).resolve().parent;arm='strict';shard=a.task
out=root/arm;out.mkdir(exist_ok=True);torch.set_num_threads(8)
manifest=json.loads((root/'manifest.json').read_text())
cities=sorted(manifest)[shard::4];rows=[];failures=[]
source=Path(subway_designer.__file__).parent
code_hash=hashlib.sha256(b''.join(p.read_bytes() for p in sorted(source.glob('*.py')))).hexdigest()
path=root/'strict.pt'
digest=hashlib.sha256(path.read_bytes()).hexdigest();ck=torch.load(path,map_location='cpu',weights_only=False)
cfg=ck['protocol']['config'];step=ck['step'];assert step==30000
assert ck['protocol']['code_sha256']==code_hash
patch_hash=hashlib.sha256((root/'gallery_topology_repair.py').read_bytes()).hexdigest()
S.topology=repaired_topology
reserved={'boston','beijing','wuxi','xian','macau'}
for bank in ['human_train_cities','geographic_train_cities','validation_cities','human_validation_cities']:assert not reserved & set(ck['protocol'][bank]),bank
model=GraphDiffusionModel(**cfg['model']).eval().requires_grad_(False);heads=design.CorridorHeads(**cfg['heads']).eval().requires_grad_(False)
model.load_state_dict(ck['ema']);heads.load_state_dict(ck['ema_heads']);diff=Diffusion(cfg['timesteps'],'clean');del ck
with torch.inference_mode():
 for city in cities:
  started=time.time()
  try:
   p=root/'inputs'/(city+'.json');assert hashlib.sha256(p.read_bytes()).hexdigest()==manifest[city]['input_sha256']
   d=json.loads(p.read_text());xy=torch.tensor(d['geo'],dtype=torch.float32)
   g=Graph(city,d['station_ids'],xy,xy.clone(),torch.tensor(d['edges'],dtype=torch.long),d['routes'],d['loops'],d['colors']);g.validate()
   batch=rich_batch([g],'cpu');batch.pop('target')
   prediction=diff.sample(model,batch,steps=24,seed=4421);values=heads(prediction,batch);layout=design.decode(g,values)
   loss,parts=design.structured_cost(layout,g,values)
   layout=design.finalize(layout,g)
   metrics=dict(city=city,seed=4421,cost=float(loss),**design.audit(layout,g));assert check_evaluation(g,layout,metrics,out,step),'Angle quality failed'
   record=layout_record(g,layout,metrics,step)
   record.update(geographic_positions=g.geo.tolist(),seed=4421,sampling_steps=24,weights='EMA',device='cpu',checkpoint_sha256=digest,input_sha256=manifest[city]['input_sha256'],arm=arm,decoder_revision="closed-loop-junction-v1",decoder_patch_sha256=patch_hash)
   rp=out/(city+'.json');rp.write_text(json.dumps(record)+'\n')
   strokes=[dict(color=color,points=points.cpu().tolist()) for color,points in stroke_paths(g,layout)]
   (out/(city+'.strokes.json')).write_text(json.dumps(dict(record_sha256=hashlib.sha256(rp.read_bytes()).hexdigest(),strokes=strokes))+'\n')
   rows.append(city);print(json.dumps(dict(arm=arm,city=city,status='complete',seconds=round(time.time()-started,2))),flush=True)
  except Exception as exc:
   failures.append(dict(city=city,error=type(exc).__name__,detail=str(exc)));traceback.print_exc();print('QUARANTINED',arm,city,flush=True)
  (root/f'progress-{a.task}.json').write_text(json.dumps(dict(arm=arm,task=a.task,total=len(cities),completed=len(rows),failures=failures,last_city=city)))
(root/f'protocol-{a.task}.json').write_text(json.dumps(dict(arm=arm,task=a.task,step=step,checkpoint_sha256=digest,code_sha256=code_hash,seed=4421,sampling_steps=24,weights='EMA',device='cpu',weights_updated=False,decoder_revision="closed-loop-junction-v1",decoder_patch_sha256=patch_hash,samples=rows,failures=failures),indent=2)+'\n')
print('SHARD_COMPLETE',a.task,len(rows),len(failures),flush=True)
