"""Collect public Baidu viewer snapshots without merging station observations."""
import concurrent.futures, datetime, hashlib, json, math, urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HELD = {'beijing','wuxi','xian','aomen','macau','macao','boston'}
# Xianyang can share the reserved Xi'an network; quarantine before downloading.
RELATED = {'xianyang'}
ALIASES = {'hongkong':'xianggang'}

def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')

def main():
    catalog=json.loads((ROOT/'catalogs/baidu-cities.json').read_text())
    version=catalog['result']['subwayVersion']
    cities=catalog['subways_city']['cities']
    def fetch(city):
        slug=city['cename'];base=dict(city=slug,city_metadata=city,source='baidu',catalog_version=version)
        if slug in HELD|RELATED:
            return dict(base,status='excluded_test_or_related_city')
        url=f'https://map.baidu.com/fwmap/upload/subway_data/sw_{slug}.xml?{version}'
        dest=ROOT/'raw/baidu'/f'{slug}.xml'
        try:
            if dest.exists():raw=dest.read_bytes()
            else:
                raw=urllib.request.urlopen(url,timeout=35).read()
                root=ET.fromstring(raw);assert root.tag=='sw'
                dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(raw)
            root=ET.fromstring(raw);assert root.tag=='sw'
            lines=[];stations=[];bend_count=0
            for line in root.findall('l'):
                points=[dict(p.attrib) for p in line.findall('p')]
                observations=[p for p in points if p.get('st')=='true']
                stations.extend(observations);bend_count+=len(points)-len(observations)
                lines.append(dict(attributes=dict(line.attrib),points=points))
            assert lines and stations
            def finite(p,keys):
                try:return all(math.isfinite(float(p[k])) for k in keys)
                except (ValueError,KeyError):return False
            byuid={}
            for p in stations:
                if p.get('uid'):byuid.setdefault(p['uid'],[]).append(p)
            conflicts=[]
            for uid,obs in byuid.items():
                fields=[k for k in ['sid','x','y','px','py'] if len({p.get(k) for p in obs})>1]
                if fields:conflicts.append(dict(uid=uid,fields=fields))
            amap_slug=ALIASES.get(slug,slug);amap_file=ROOT/'raw/amap'/f'{amap_slug}.json'
            overlap=None
            if amap_file.exists():
                amap=json.loads(amap_file.read_text())
                an={s['n'] for line in amap['l'] for s in line['st']}
                bn={p.get('sid','') for p in stations}
                overlap=dict(amap_city=amap_slug,exact_name_overlap=len(an&bn),amap_names=len(an),baidu_names=len(bn),amap_only=sorted(an-bn),baidu_only=sorted(bn-an),status='candidate_only_not_identity_or_topology_verified')
            audit=dict(route_records=len(lines),station_observations=len(stations),unique_nonempty_station_uids=len(byuid),missing_uids=sum(not p.get('uid') for p in stations),nonstation_shape_points=bend_count,missing_or_invalid_schematic=sum(not finite(p,['x','y']) for p in stations),missing_or_invalid_geographic_fields=sum(not finite(p,['px','py']) for p in stations),conflicting_uid_observations=conflicts,amap_overlap=overlap,training_ready=False)
            write(ROOT/'normalized/baidu'/f'{slug}.json',dict(city=slug,source='baidu',root_attributes=dict(root.attrib),routes=lines,audit=audit,coordinate_system='Native px/py projected fields; CRS and conversion not yet verified. x/y are schematic coordinates. Preserve observations; do not merge by names or average conflicts.'))
            return dict(base,status='downloaded',url=url,file=str(dest.relative_to(ROOT)),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),retrieved_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),audit=audit)
        except Exception as exc:return dict(base,status='failed',url=url,error=str(exc))
    rows=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for row in pool.map(fetch,cities):
            rows.append(row);print(row['city'],row['status'],flush=True)
            write(ROOT/'manifests/baidu.json',rows)
    good=[r for r in rows if r['status']=='downloaded']
    write(ROOT/'audits/baidu_summary.json',dict(catalog_version=version,catalog_cities=len(cities),downloaded=len(good),international_catalog_entries=sum(c['code']>10000 for c in cities),international_downloaded=[r['city_metadata'] for r in good if r['city_metadata']['code']>10000],excluded=[r['city'] for r in rows if r['status'].startswith('excluded')],failed=[r for r in rows if r['status']=='failed'],amap_overlap_candidates=sum(r['audit']['amap_overlap'] is not None for r in good),training_ready=0,policy='Retain Baidu and Amap as separate references. Align station identity, route topology, snapshot coverage and CRS before pairing. Never average reference coordinates. Sample cities before references to avoid overweighting multi-reference cities. Keep all providers, versions, subgraphs and shared networks in the same split.'))

if __name__=='__main__':main()
