"""Inference from frozen gallery weights with a recorded shared-loop-junction repair."""
import argparse,hashlib,json
from pathlib import Path
import torch
import subway_designer
from subway_designer.data import Graph
from subway_designer.model import GraphDiffusionModel
from subway_designer.diffusion import Diffusion
from subway_designer.principles import rich_batch
from subway_designer import structured as S
from gallery_topology_repair import topology as repaired_topology
ap=argparse.ArgumentParser();ap.add_argument('--arm',required=True);a=ap.parse_args()
root=Path(__file__).resolve().parent;out=root/a.arm;out.mkdir(exist_ok=True)
assert not (out/'protocol.json').exists()
final=a.arm in ['adamw','opal']
if final:
 from subway_designer import design_v10 as D
 from subway_designer.bundles import stroke_paths
 from subway_designer.train_design import layout_record,check_evaluation
 path=Path('/data/scratch/jhliang/metro-v10-final-five-20261130')/(a.arm+'.pt')
else:
 D=S
 from subway_designer.train_structured import layout_record,check_evaluation
 path=Path('/data/scratch/jhliang/subway-gallery-20261130')/(a.arm+'.pt')
source=Path(subway_designer.__file__).parent
base_hash=hashlib.sha256(b''.join(p.read_bytes() for p in sorted(source.glob('*.py')))).hexdigest()
patch_hash=hashlib.sha256((root/'gallery_topology_repair.py').read_bytes()).hexdigest()
ck=torch.load(path,map_location='cpu',weights_only=False);cfg=ck['protocol']['config'];step=ck['step']
assert step==dict(control=41000,spacing=42032,adamw=30000,opal=30000)[a.arm]
if final:assert ck['protocol']['code_sha256']==base_hash
model=GraphDiffusionModel(**cfg['model']).eval().requires_grad_(False);heads=D.CorridorHeads(**cfg['heads']).eval().requires_grad_(False)
model.load_state_dict(ck['ema']);heads.load_state_dict(ck['ema_heads']);diff=Diffusion(cfg['timesteps'],'clean');del ck
torch.set_num_threads(8);digest=hashlib.sha256(path.read_bytes()).hexdigest();manifest=json.loads((root/'manifest.json').read_text());rows=[];comparisons={};old_topology=S.topology
with torch.inference_mode():
 for city in ['singapore','belgrade','sarajevo']:
  p=root/'inputs'/(city+'.json');d=json.loads(p.read_text())
  def graph():
   xy=torch.tensor(d['geo'],dtype=torch.float32)
   g=Graph(city,d['station_ids'],xy,xy.clone(),torch.tensor(d['edges'],dtype=torch.long),d['routes'],d['loops'],d['colors']);g.validate();return g
  g=graph();batch=rich_batch([g],'cpu');batch.pop('target');raw=diff.sample(model,batch,steps=24,seed=4421);values=heads(raw,batch)
  if city=='singapore':
   S.topology=old_topology;before=D.decode(g,values);bm=D.audit(before,g,**({} if final else {'spacing':cfg.get('map_spacing')}));comparisons[city]={'before':bm};g=graph()
  S.topology=repaired_topology;layout=D.decode(g,values)
  loss,_=D.structured_cost(layout,g,values,**({} if final else {'spacing':cfg.get('map_spacing')}))
  metrics=dict(city=city,seed=4421,cost=float(loss),**D.audit(layout,g,**({} if final else {'spacing':cfg.get('map_spacing')})))
  assert check_evaluation(g,layout,metrics,out,step)
  if city=='singapore':comparisons[city]['after']=metrics
  record=layout_record(g,layout,metrics,step);record.update(geographic_positions=g.geo.tolist(),seed=4421,sampling_steps=24,weights='EMA',device='cpu',checkpoint_sha256=digest,input_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),arm=a.arm,provenance=manifest[city],decoder_revision='closed-loop-junction-v1',decoder_patch_sha256=patch_hash)
  rp=out/(city+'.json');rp.write_text(json.dumps(record)+'\n')
  if final:
   ss=[dict(color=color,points=points.cpu().tolist()) for color,points in stroke_paths(g,layout)]
   (out/(city+'.strokes.json')).write_text(json.dumps(dict(record_sha256=hashlib.sha256(rp.read_bytes()).hexdigest(),strokes=ss))+'\n')
  rows.append(metrics);print(a.arm,city,'VALID',len(g.ids),flush=True)
(out/'protocol.json').write_text(json.dumps(dict(arm=a.arm,step=step,checkpoint_sha256=digest,base_code_sha256=base_hash,decoder_patch_sha256=patch_hash,decoder_revision='closed-loop-junction-v1',seed=4421,sampling_steps=24,weights='EMA',device='cpu',weights_updated=False,samples=rows,paired_same_prediction_decoder_audit=comparisons),indent=2)+'\n')
print('ARM_COMPLETE',a.arm,flush=True)
