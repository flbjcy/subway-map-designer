"""Verify the repaired decoder on the captured 4,000-update failure weights."""
import argparse,json
from pathlib import Path
import torch
from .data import Graph
from .model import GraphDiffusionModel
from .diffusion import Diffusion
from .structured import CorridorHeads,decode,audit
from .principles import rich_batch

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--replay',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    torch.set_num_threads(4)
    cfg=json.loads(Path('configs/structured_v8_repaired_50k.json').read_text())
    state=torch.load(args.replay/'replayed-eval-4000.pt',map_location='cuda',weights_only=False)
    m=GraphDiffusionModel(**cfg['model']).cuda().eval();h=CorridorHeads(**cfg['heads']).cuda().eval()
    m.load_state_dict(state['model']);h.load_state_dict(state['heads']);d=Diffusion(1000,'clean').cuda()
    manifest=json.loads(Path('data/structured_v8/manifest.json').read_text());key=manifest['geographic_validation']['paris'][0]
    g=Graph.from_dict(json.loads(Path('data/structured_v8',key+'.json').read_text()))
    with torch.no_grad():
        batch=rich_batch([g],'cuda');batch.pop('target');layout=decode(g,h(d.sample(m,batch,steps=24,seed=4421),batch));metrics=audit(layout,g)
    before=json.loads((args.replay/'failure-details.json').read_text())
    assert metrics['angle_quality_pass'] and metrics['max_path_angle_degrees']<.05
    assert all(metrics[k] for k in ['finite_geometry','stations_preserved','edges_preserved','endpoints_preserved'])
    report=dict(checkpoint_step=4000,city='paris',seed=4421,old_max_angle=before['metrics']['max_path_angle_degrees'],new_max_angle=metrics['max_path_angle_degrees'],old_worst_piece=before['worst_segments'][0],repaired_metrics=metrics,passed=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)

if __name__=='__main__':main()
