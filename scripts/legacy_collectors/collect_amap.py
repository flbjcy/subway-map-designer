import concurrent.futures,datetime,hashlib,json,re,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
HELD={'beijing','boston','wuxi','macau','macao','aomen','xian',"xi'an",'peking','北京','波士顿','無錫','无锡','澳门','澳門','西安'}
page=(ROOT/'catalogs/amap-index.html').read_text()
cities=list(dict.fromkeys(re.findall(r'id="(\d+)" cityname="([^"]+)">([^<]+)',page)))
known={city for _,city,_ in cities}
ssr=(ROOT/'catalogs/amap-ssr.html').read_text()
for slug in sorted(set(re.findall(r'/ssr/subway/([a-z-]+-\d+)',ssr))):
 city,code=slug.rsplit('-',1)
 if city not in known:cities.append((code,city,city));known.add(city)
records=[]
def fetch(item):
 code,city,name=item
 if city in HELD or name in HELD:return dict(city=city,name=name,status='excluded_test_city')
 url=f'https://map.amap.com/service/subway?srhdata={code}_drw_{city}.json'
 dest=ROOT/'raw/amap'/f'{city}.json'
 prior=dest
 for attempt in range(2):
  try:
   if dest.exists():b=dest.read_bytes()
   elif prior.exists():b=prior.read_bytes()
   else:b=urllib.request.urlopen(url,timeout=35).read()
   d=json.loads(b);assert d.get('l') and all('st' in l for l in d['l'])
   dest.write_bytes(b)
   return dict(city=city,name=name,source='amap',url=url,file=str(dest.relative_to(ROOT)),status='downloaded',kind='geographic_and_schematic_same_records',sha256=hashlib.sha256(b).hexdigest(),bytes=len(b),route_records=len(d['l']),station_occurrences=sum(len(l['st']) for l in d['l']),retrieved_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),license='Amap proprietary; public availability is not a training or redistribution license',geographic_crs='Amap native; expected GCJ-02, not converted')
  except Exception as e:
   if attempt==1:return dict(city=city,name=name,url=url,status='failed',error=str(e))
   time.sleep(1)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
 for r in pool.map(fetch,cities):
  records.append(r);print(r['city'],r['status'],r.get('route_records',''),flush=True)
  (ROOT/'manifests/amap.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
(ROOT/'split_policy.json').write_text(json.dumps(dict(test_cities=['beijing','boston','wuxi','macau','xian'],excluded_aliases=sorted(HELD),policy='Never download test networks into training collection. Exclude whole cities, subgraphs, historical versions and augmentations; no test data for validation or normalization fitting.',model_work='paused_until_data_inventory_review'),ensure_ascii=False,indent=2))
