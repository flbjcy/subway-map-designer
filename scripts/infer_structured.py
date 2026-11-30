"""Generate one layout from a trusted local structured-model checkpoint."""
import argparse,hashlib,json
from pathlib import Path
import torch
from subway_designer.data import Graph
from subway_designer.model import GraphDiffusionModel
from subway_designer.diffusion import Diffusion
from subway_designer.principles import rich_batch
from subway_designer.structured import CorridorHeads,decode,audit,structured_cost
from subway_designer.train_structured import layout_record

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--graph',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cpu');p.add_argument('--seed',type=int,default=4421);p.add_argument('--steps',type=int,default=24);a=p.parse_args()
 ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False);cfg=ck['protocol']['config'];torch.set_num_threads(4)
 model=GraphDiffusionModel(**cfg['model']).to(a.device).eval();model.load_state_dict(ck['ema']);heads=CorridorHeads(**cfg['heads']).to(a.device).eval();heads.load_state_dict(ck['ema_heads']);diffusion=Diffusion(cfg['timesteps'],'clean').to(a.device)
 d=json.loads(a.graph.read_text());xy=torch.tensor(d['geo'],dtype=torch.float32);g=Graph(d['city'],d['station_ids'],xy,xy.clone(),torch.tensor(d['edges'],dtype=torch.long),d['routes'],d['loops'],d['colors']);g.validate();batch=rich_batch([g],a.device);batch.pop('target')
 with torch.inference_mode():
  raw=diffusion.sample(model,batch,steps=a.steps,seed=a.seed);values=heads(raw,batch);layout=decode(g,values);loss,_=structured_cost(layout,g,values);metrics=dict(cost=float(loss),**audit(layout,g));record=layout_record(g,layout,metrics,ck['step'])
 record.update(geographic_positions=g.geo.tolist(),seed=a.seed,sampling_steps=a.steps,checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),weights='EMA');a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(record,indent=2)+'\n');print(a.output)
if __name__=='__main__':main()
