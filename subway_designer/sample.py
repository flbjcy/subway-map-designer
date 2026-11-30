"""Generate development samples from a trusted local checkpoint."""
import argparse,json
from pathlib import Path
import torch
from .data import collate,load_split
from .diffusion import Diffusion
from .model import GraphDiffusionModel
from .evaluate import metrics
from .render import render_comparison
from .synthetic import examples

def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--data',type=Path)
 p.add_argument('--synthetic',action='store_true');p.add_argument('--output',type=Path,required=True)
 p.add_argument('--device',default='cpu');p.add_argument('--seed',type=int,default=20261128);a=p.parse_args()
 torch.set_num_threads(2)
 # Only load checkpoints produced by this project or another trusted source.
 state=torch.load(a.checkpoint,map_location=a.device,weights_only=False);cfg=state['config']
 m=GraphDiffusionModel(**cfg['model']).to(a.device);m.load_state_dict(state['model'])
 diffusion=Diffusion(cfg['timesteps'],cfg.get('prediction_type','epsilon')).to(a.device)
 if not a.synthetic and a.data is None:p.error('--data is required without --synthetic')
 graphs=examples() if a.synthetic else load_split(a.data,'validation')
 evaluation_kind='training_graph_diagnostic_only' if a.synthetic else json.loads((a.data/'split.json').read_text()).get('evaluation_kind','held_out_development_cities')
 subtitle='Training diagnostic; not an unseen-city result' if evaluation_kind=='training_graph_diagnostic_only' else 'Development validation city; not a final test city'
 a.output.mkdir(parents=True,exist_ok=True);rows=[]
 for i,g in enumerate(graphs):
  result=diffusion.sample(m,collate([g],a.device),steps=cfg['sample_steps'],seed=a.seed+i)[0,:len(g.ids)]
  rows.append(dict(city=g.name,seed=a.seed+i,generated=metrics(result,g),geographic_baseline=metrics(g.geo,g),reference=metrics(g.target,g)))
  render_comparison(g,result,a.output/f'{g.name}.png',subtitle=subtitle)
  (a.output/f'{g.name}.json').write_text(json.dumps(dict(station_ids=g.ids,positions=result.cpu().tolist(),edges=g.edges.tolist(),routes=g.routes,loops=g.loops),indent=2))
 (a.output/'metrics.json').write_text(json.dumps(rows,indent=2));print(json.dumps([dict(city=r['city'],rmse=r['generated']['coordinate_rmse'],crossings=r['generated']['nonincident_crossings']) for r in rows],indent=2))
if __name__=='__main__':main()
