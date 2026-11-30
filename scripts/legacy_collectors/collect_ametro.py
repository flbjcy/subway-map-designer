import concurrent.futures,hashlib,json,re,time,urllib.request,urllib.parse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];DEST=ROOT/'raw/ametro';DEST.mkdir(exist_ok=True)
tree=json.loads((ROOT/'catalogs/ametro-tree.json').read_text());sha=tree['sha'];prefix='app/src/main/assets/map_files/'
held=['beijing','peking','boston','wuxi','macau','macao','xian'];tasks=[];records=[]
for x in tree['tree']:
 path=x['path']
 if not path.startswith(prefix) or not path.endswith('.json'):continue
 tail=path[len(prefix):]
 if '/' not in tail:continue
 city,rest=tail.split('/',1);norm=re.sub('[^a-z]','',city.lower())
 if any(v in norm for v in held) or norm=='lostheaven':continue
 if rest=='index.json' or rest.startswith(('schemes/','transports/','texts/')):tasks.append((city,path,tail))
def fetch(it):
 city,path,tail=it;url='https://raw.githubusercontent.com/RomanGolovanov/ametro/'+sha+'/'+urllib.parse.quote(path);dest=DEST/tail
 for attempt in range(2):
  try:
   b=dest.read_bytes() if dest.exists() else urllib.request.urlopen(url,timeout=30).read();json.loads(b);dest.parent.mkdir(exist_ok=True,parents=True);dest.write_bytes(b)
   return dict(city_or_variant=city,source='ametro_pmetro_derivative',url=url,file=str(dest.relative_to(ROOT)),status='downloaded',sha256=hashlib.sha256(b).hexdigest(),bytes=len(b),revision=sha,kind='structured_schematic_and_topology_not_geographically_paired')
  except Exception as e:
   if attempt==1:return dict(city_or_variant=city,url=url,status='failed',error=str(e))
   time.sleep(1)
print('files',len(tasks),flush=True)
with concurrent.futures.ThreadPoolExecutor(4) as pool:
 for i,r in enumerate(pool.map(fetch,tasks)):
  records.append(r)
  if i%100==0 or r['status']!='downloaded':print(i,r['city_or_variant'],r['status'],flush=True)
  if i%20==0:(ROOT/'manifests/ametro.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
(ROOT/'manifests/ametro.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
print('complete',len(records),flush=True)
