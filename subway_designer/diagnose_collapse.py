"""Read-only checkpoint probes for station feature collapse and signal sensitivity."""
import argparse,json
from pathlib import Path
import torch
from .model import GraphDiffusionModel
from .data import load_split,collate
from .diffusion import Diffusion

def main():
 p=argparse.ArgumentParser();p.add_argument('--stable-intervention',action='store_true');p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 torch.set_num_threads(2);torch.manual_seed(42)
 state=torch.load(a.checkpoint,map_location='cpu',weights_only=False);cfg=state['config']
 cfg['model']['stable_blocks']=a.stable_intervention or cfg['model'].get('stable_blocks',False)
 m=GraphDiffusionModel(**cfg['model']).eval();m.load_state_dict(state['model']);d=Diffusion(cfg['timesteps'],cfg.get('prediction_type','epsilon'))
 g=next(g for g in load_split(a.data,'train') if g.name=='hangzhou');b=collate([g]);layers={}
 def hook(name):
  def fn(module,inputs,out):
   if isinstance(out,tuple):out=out[0]
   if out.ndim==3:
    layers[name]=dict(rms=float(out.square().mean().sqrt()),station_std=float(out.std(dim=1).mean()))
  return fn
 handles=[]
 for name,module in m.named_modules():
  if name in ['feature_embed','encoder_norm','coordinate_embed','output'] or (name.startswith(('encoder.','denoiser.')) and name.count('.')==1):handles.append(module.register_forward_hook(hook(name)))
 reports=[]
 with torch.no_grad():
  for time in [0,500,999]:
   t=torch.tensor([time]);noise=torch.randn_like(b['target']);x=d.add_noise(b['target'],t,noise);pred=m(x,t,b);disp=pred-b['geo']
   reports.append(dict(t=time,layers=dict(layers),displacement_std=float(disp.std(dim=1).mean()),time_embedding_rms=float(m.time_embedding(t).square().mean().sqrt()),position_mse=float((pred-b['target']).square().mean())))
  norms=sorted([(name,float(p.norm()),float(p.abs().max())) for name,p in m.named_parameters()],key=lambda x:x[1],reverse=True)[:12]
 result=dict(step=state['step'],city=g.name,probes=reports,largest_parameter_norms=norms)
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
