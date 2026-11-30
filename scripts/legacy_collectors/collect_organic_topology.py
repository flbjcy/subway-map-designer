import concurrent.futures,hashlib,json,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
items=[r for r in json.loads((ROOT/'manifests/organicmaps.json').read_text()) if r['status']=='downloaded'];records=[]
def fetch(r):
 dest=ROOT/Path(r['file']).with_suffix('.yaml');url=r['url'].replace('.geojson','.yaml')
 try:
  b=dest.read_bytes() if dest.exists() else urllib.request.urlopen(url,timeout=30).read()
  assert b'stations:' in b and b'routes:' in b
  dest.write_bytes(b)
  return dict(city=r['city'],country=r['country'],status='downloaded',url=url,file=str(dest.relative_to(ROOT)),sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))
 except Exception as e:return dict(city=r['city'],url=url,status='failed',error=str(e))
with concurrent.futures.ThreadPoolExecutor(4) as pool:
 for i,r in enumerate(pool.map(fetch,items)):
  records.append(r)
  if i%50==0 or r['status']!='downloaded':print(i,r['city'],r['status'],flush=True)
  (ROOT/'manifests/organicmaps_topology.json').write_text(json.dumps(records,indent=2))
