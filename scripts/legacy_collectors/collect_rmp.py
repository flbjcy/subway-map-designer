"""Pinned real-world RMP drawings. Exclude reserved cities before downloading graph data."""
from pathlib import Path
import json,urllib.request,hashlib,datetime,concurrent.futures,re
ROOT=Path(__file__).resolve().parents[1];tree=json.loads((ROOT/'catalogs/rmp-gallery-tree.json').read_text());rev=tree['sha']
excluded={'beijing','boston','wuxi','macau','macao','xian','berlin'}
paths=[x['path'] for x in tree['tree'] if x['path'].startswith('public/resources/real_world/') and x['path'].endswith('.json')]
base=f'https://raw.githubusercontent.com/railmapgen/rmp-gallery/{rev}/'
def one(path):
 city=Path(path).stem
 if re.sub('[^a-z]','',city.lower()) in excluded:return dict(city=city,status='excluded_reserved')
 row=dict(city=city,source='rmp_gallery',revision=rev,files=[],retrieved_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
 try:
  for name in [path,f'public/resources/metadata/{city}.json']:
   url=base+name;p=ROOT/'raw/rmp-gallery'/name;p.parent.mkdir(parents=True,exist_ok=True)
   b=p.read_bytes() if p.exists() else urllib.request.urlopen(url,timeout=40).read();json.loads(b);p.write_bytes(b)
   row['files'].append(dict(path=str(p.relative_to(ROOT)),url=url,sha256=hashlib.sha256(b).hexdigest(),bytes=len(b)))
  row['status']='downloaded_unverified'
 except Exception as e:row.update(status='failed',error=str(e))
 return row
with concurrent.futures.ThreadPoolExecutor(4) as pool:rows=list(pool.map(one,paths))
(ROOT/'manifests/rmp-gallery.json').write_text(json.dumps(rows,indent=2)+'\n')
from collections import Counter
print(dict(Counter(r['status'] for r in rows)),flush=True)
