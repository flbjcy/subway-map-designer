"""Reproducible warped-input diagnostics; training examples, not generalization."""
import argparse,json
from pathlib import Path
import torch
from .synthetic import examples
from .data import normalized

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    graphs=examples()
    for g in graphs:
        q=g.target
        # Smooth, asymmetric deformation, not just the identity mapping.
        g.geo=torch.tensor(normalized(torch.stack([q[:,0]+.18*torch.sin(3*q[:,1])+.09*q[:,1].square(),
                          q[:,1]+.17*torch.cos(2.7*q[:,0])+.12*q[:,0]],-1)))
        g.validate();(args.output/f'{g.name}.json').write_text(json.dumps(g.as_dict()))
    (args.output/'split.json').write_text(json.dumps(dict(train=[g.name for g in graphs],validation=[g.name for g in graphs],
         evaluation_kind='training_graph_diagnostic_only',scope='Six warped toy inputs. Memorization/integration diagnostic only.')))
if __name__=='__main__':main()
