import argparse,json
from .data import prepare_amap
p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True)
a=p.parse_args();s=prepare_amap(a.source,a.output)
print(json.dumps(dict(train=len(s['train']),validation=len(s['validation']),excluded=len(s['excluded']),validation_cities=s['validation']),indent=2))
