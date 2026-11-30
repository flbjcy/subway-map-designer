import concurrent.futures,datetime,hashlib,io,json,re,time,urllib.parse,urllib.request,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];DEST=ROOT/'raw/pmetro';DEST.mkdir(exist_ok=True)
tree=json.loads((ROOT/'catalogs/pmetro-tree.json').read_text());sha=tree['sha']
tasks=[x['path'] for x in tree['tree'] if x['path'].startswith('download/') and x['path'].endswith('.zip')]
held=['beijing','peking','boston','wuxi','macau','macao','xian']
def fetch(path):
 stem=Path(path).stem;norm=re.sub('[^a-z]','',stem.lower())
 if any(x in norm for x in held):return dict(city_or_variant=stem,status='excluded_test_city')
 if norm=='lostheaven':return dict(city_or_variant=stem,status='excluded_fictional_network')
 url='https://raw.githubusercontent.com/pmetro/pmetro.github.io/'+sha+'/'+urllib.parse.quote(path)
 dest=DEST/Path(path).name
 for attempt in range(2):
  try:
   b=dest.read_bytes() if dest.exists() else urllib.request.urlopen(url,timeout=30).read()
   outer=zipfile.ZipFile(io.BytesIO(b));assert outer.testzip() is None
   pmzs=[n for n in outer.namelist() if n.lower().endswith('.pmz')];assert pmzs
   metadata=[];schemes=0;transports=0
   for pmz in pmzs:
    inner=zipfile.ZipFile(io.BytesIO(outer.read(pmz)));assert inner.testzip() is None
    schemes+=sum(n.lower().endswith('.map') for n in inner.namelist());transports+=sum(n.lower().endswith('.trp') for n in inner.namelist())
    for n in inner.namelist():
     if n.lower().endswith('.cty'):
      raw=inner.read(n)
      try:s=raw.decode('utf-8-sig')
      except UnicodeDecodeError:s=raw.decode('cp1251',errors='replace')
      metadata.append(dict(file=n,text=s))
   dest.write_bytes(b)
   return dict(city_or_variant=stem,source='pmetro',kind='schematic_and_topology_not_geographically_paired',url=url,file=str(dest.relative_to(ROOT)),status='downloaded',sha256=hashlib.sha256(b).hexdigest(),bytes=len(b),schematic_files=schemes,transport_files=transports,metadata=metadata,revision=sha,retrieved_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),license='Map authorship and rights vary; retain package metadata; not assumed covered by software license',pairing_status='unmatched; historical network version must be checked')
  except Exception as e:
   if attempt==1:return dict(city_or_variant=stem,url=url,status='failed',error=str(e))
   time.sleep(1)
records=[]
with concurrent.futures.ThreadPoolExecutor(4) as pool:
 for i,r in enumerate(pool.map(fetch,tasks)):
  records.append(r)
  if i%20==0 or r['status']!='downloaded':print(i,r['city_or_variant'],r['status'],flush=True)
  (ROOT/'manifests/pmetro.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
print('complete',len(records),flush=True)
