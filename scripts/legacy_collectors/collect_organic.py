import concurrent.futures,datetime,hashlib,json,re,time,unicodedata,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];DEST=ROOT/'raw/organicmaps';DEST.mkdir(exist_ok=True)
STAGE=ROOT/'catalogs/organic-countries';STAGE.mkdir(exist_ok=True)
BASE='https://cdn.organicmaps.app/subway/'
def excluded(s):
 s=unicodedata.normalize('NFKD',s).encode('ascii','ignore').decode().lower();s=re.sub('[^a-z]','',s)
 return any(x in s for x in ['beijing','peking','boston','wuxi','macau','macao','xian'])
def get(url):return urllib.request.urlopen(url,timeout=35).read()
index=(ROOT/'catalogs/organic-index.html').read_text()
countries=sorted(set(re.findall(r'href="([a-z-]+\.html)"',index))-{'render.html','index.html'})
def catalog(country):
 try:
  b=get(BASE+country);(STAGE/country).write_bytes(b)
  return [(country[:-5],p) for p in sorted(set(re.findall(r'href="([^"/]+\.geojson)"',b.decode())))]
 except Exception as e:print('catalog failed',country,str(e),flush=True);return []
tasks=[]
with concurrent.futures.ThreadPoolExecutor(4) as pool:
 for items in pool.map(catalog,countries):tasks.extend(items)
print('catalogued',len(tasks),'networks',flush=True)
records=[]
def fetch(item):
 country,path=item;city=path[:-8]
 if excluded(city):return dict(city=city,country=country,status='excluded_test_city')
 url=BASE+path;dest=DEST/path
 for attempt in range(2):
  try:
   b=dest.read_bytes() if dest.exists() else get(url);d=json.loads(b);assert d['type']=='FeatureCollection';dest.write_bytes(b)
   types={}
   for f in d['features']:
    k=(f.get('geometry') or {}).get('type','null');types[k]=types.get(k,0)+1
   return dict(city=city,country=country,source='organicmaps_osm',kind='geographic_only_not_paired',url=url,file=str(dest.relative_to(ROOT)),status='downloaded',sha256=hashlib.sha256(b).hexdigest(),bytes=len(b),feature_types=types,retrieved_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),license='OpenStreetMap ODbL; attribution OpenStreetMap contributors; Organic Maps subway validator')
  except Exception as e:
   if attempt==1:return dict(city=city,country=country,url=url,status='failed',error=str(e))
   time.sleep(1)
with concurrent.futures.ThreadPoolExecutor(4) as pool:
 for i,r in enumerate(pool.map(fetch,tasks)):
  records.append(r)
  if i%20==0 or r['status']!='downloaded':print(i,r['city'],r['status'],flush=True)
  (ROOT/'manifests/organicmaps.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
print('complete',len(records),flush=True)
