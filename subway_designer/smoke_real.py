"""One real-data update and short sampling pass on the proposed full-size model."""
import argparse,json,time
from pathlib import Path
import torch
from .data import collate,load_split
from .model import GraphDiffusionModel
from .diffusion import Diffusion
from .objective import objective,make_input
from .losses import noise_loss,geometric_losses,weighted_geometry

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',type=Path);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cpu');a=p.parse_args()
 torch.set_num_threads(2);torch.manual_seed(4321);device=torch.device(a.device)
 graphs=load_split(a.data,'train');graphs=[max(graphs,key=lambda g:len(g.ids)),min(graphs,key=lambda g:len(g.ids))]
 cfg=json.loads(a.config.read_text()) if a.config else dict(model=dict(dropout=0),timesteps=1000)
 batch=collate(graphs,device);model=GraphDiffusionModel(**cfg['model']).to(device);diff=Diffusion(cfg['timesteps'],cfg.get('prediction_type','epsilon')).to(device)
 optim=torch.optim.AdamW(model.parameters(),lr=3e-4)
 t=torch.tensor([100,200],device=device);eps=torch.randn_like(batch['target']);x,t=make_input(diff,batch,t,eps)
 before=model.output[-1].weight.detach().clone();started=time.monotonic()
 pred=model(x,t,batch);clean=diff.clean_estimate(x,t,pred)
 loss,terms=objective(pred,x,eps,t,batch,graphs,diff,cfg,2*cfg.get('geometry_warmup_steps',200)+2)
 loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optim.step()
 assert torch.isfinite(loss) and torch.isfinite(grad)
 assert not torch.equal(before,model.output[-1].weight)
 result=diff.sample(model,batch,steps=5,seed=42);assert result.shape==batch['target'].shape and torch.isfinite(result).all()
 report=dict(parameter_counts=model.parameter_counts(),prediction_type=diff.prediction_type,cities=[g.name for g in graphs],station_counts=[len(g.ids) for g in graphs],device=str(device),torch=torch.__version__,loss=float(loss.detach()),gradient_norm=float(grad),optimizer_update_verified=True,finite_sampling_verified=True,seconds=time.monotonic()-started,scope='Integration test only. One update does not establish trained quality.')
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
