"""Fetch one cataloged source file and require its original SHA-256 digest."""
import argparse,hashlib,json,urllib.request
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--file',required=True,help='Exact file entry in the source manifest');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 rows=json.loads(a.manifest.read_text());matches=[r for r in rows if r.get('file')==a.file];assert len(matches)==1,'Expected exactly one source record';r=matches[0];assert r['url'].startswith('https://') and r.get('sha256');assert not a.output.exists(),'Refusing to overwrite an existing snapshot'
 raw=urllib.request.urlopen(urllib.request.Request(r['url'],headers={'User-Agent':'SubwayMapDesignerResearch/1.0'}),timeout=60).read();assert hashlib.sha256(raw).hexdigest()==r['sha256'],'Source changed since collection; audit it as a new snapshot'
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_bytes(raw);print(a.output)
if __name__=='__main__':main()
