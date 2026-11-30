"""Isolated, explicit test-only preparation. Never relax development exclusions."""
import argparse,collections,json,math,re
from pathlib import Path
import torch
import yaml
from .data import Graph,normalized,city_key,HELD_OUT


def project(lonlat):
    lat0=sum(p[1] for p in lonlat)/len(lonlat)
    return torch.tensor(normalized([[lon*math.cos(math.radians(lat0)),lat] for lon,lat in lonlat]))


def amap(city,raw):
    d=json.loads(raw.read_text());groups=collections.defaultdict(list);routes=[];loops=[];colors=[];membership=[]
    for line in d['l']:
        seq=[]
        for st in line['st']:
            key=st.get('poiid') or 'sid:'+st.get('sid','');assert key!='sid:'
            groups[key].append(st);seq.append(key)
            if line['ls'] not in st.get('r','').split('|'):membership.append([line['ls'],st['n']])
        routes.append(seq);loops.append(line.get('lo')=='1');colors.append('#'+line['cl'].lstrip('#'))
    assert not membership,membership
    for key,obs in groups.items():
        for field in ['n','sl','p']:assert len({s[field] for s in obs})==1,(city,key,field)
    ids=list(groups);index={key:i for i,key in enumerate(ids)}
    lonlat=[list(map(float,obs[0]['sl'].split(','))) for obs in groups.values()]
    xy=[list(map(float,obs[0]['p'].split())) for obs in groups.values()]
    target=torch.tensor(normalized([[x,-y] for x,y in xy]));routes=[[index[key] for key in r] for r in routes]
    graph=build(city,ids,project(lonlat),target,routes,loops,colors)
    return graph,dict(reference_available=True,source='Amap paired geographic/schematic records',station_names=[v[0]['n'] for v in groups.values()],station_count=len(ids),route_records=len(routes),edge_count=len(graph.edges),identity_conflicts=0,membership_conflicts=0,operator_completeness='Not independently certified; preserves every station and connection in downloaded snapshot')


def build(city,ids,geo,target,routes,loops,colors):
    assert city_key(city) in HELD_OUT,'This loader is reserved for explicit final-test cities'
    edges=set()
    for seq,loop in zip(routes,loops):
        pairs=list(zip(seq,seq[1:]))
        if loop and seq[0]!=seq[-1]:pairs.append((seq[-1],seq[0]))
        assert all(a!=b for a,b in pairs)
        edges.update(tuple(sorted(pair)) for pair in pairs)
    g=Graph(city,ids,geo,target,torch.tensor(sorted(edges),dtype=torch.long),routes,loops,colors);g.validate();return g


def boston(raw):
    d=yaml.safe_load((raw/'boston.yaml').read_text());osm=json.loads((raw/'boston-osm-stations.json').read_text())
    def key(s):return re.search(r'\(([nwr]\d+)\)$',s)[1]
    ids=[key(s) for s in d['stations']];assert len(ids)==len(set(ids));index={key:i for i,key in enumerate(ids)}
    objects={e['type'][0]+str(e['id']):e for e in osm['elements']};assert set(ids)<=objects.keys(),sorted(set(ids)-objects.keys())
    lonlat=[]
    for station_id in ids:
        obj=objects[station_id];point=obj if obj['type']=='node' else obj['center'];lonlat.append([point['lon'],point['lat']])
    routes=[];colors=[];route_names=[];seen=set();covered=set()
    for route in d['routes']:
        for seq in route['itineraries'].values():
            keys=[key(s) for s in seq];covered.update(keys);r=[index[k] for k in keys]
            canonical=(route['ref'],min(tuple(r),tuple(reversed(r))))
            if canonical in seen:continue
            seen.add(canonical);routes.append(r);colors.append(route['colour']);route_names.append(route['ref'])
    assert covered==set(ids),'Some source stations would be omitted'
    geo=project(lonlat)
    # Graph has a required target tensor; this placeholder is NEVER scored as a
    # human reference or passed to the sampler. Boston has no paired target.
    g=build('boston',['osm:'+k for k in ids],geo,geo.clone(),routes,[False]*len(routes),colors)
    return g,dict(reference_available=False,source='Organic Maps/OSM canonical station IDs and route itineraries; OSM node coordinates or object bounding-box centers',station_names=[re.sub(r' \([nwr]\d+\)$','',s) for s in d['stations']],station_count=len(ids),route_records=len(routes),route_names=route_names,edge_count=len(g.edges),geometry_reconciliation='All canonical source IDs resolved; no averaging differing line-platform coordinates. Reverse route duplicates removed without removing edges.',scope='Rail network in source, including four Green branches and Mattapan; no Silver Line bus service or commuter rail. No matched human schematic reference.')


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();out=a.root/'graphs';out.mkdir(exist_ok=True);audits={}
    train=Path(__file__).resolve().parents[1]/'data/amap_all45'
    training_ids=set()
    for name in json.loads((train/'split.json').read_text())['train']:
        training_ids.update(json.loads((train/(name+'.json')).read_text())['station_ids'])
    for city in ['beijing','wuxi','macau','xian','boston']:
        if city=='boston' and not (a.root/'raw/boston-osm-stations.json').exists():continue
        g,meta=boston(a.root/'raw') if city=='boston' else amap(city,a.root/'raw'/(city+'.json'))
        assert not (set(g.ids)&training_ids),(city,'station identity overlaps training')
        (out/(city+'.json')).write_text(json.dumps(dict(**g.as_dict(),test_metadata=meta),ensure_ascii=False,indent=2))
        audits[city]=dict(**meta,training_station_overlap=0,graph_validated=True);print(city,len(g.ids),len(g.edges),flush=True)
    (a.root/'preparation-audit.json').write_text(json.dumps(audits,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
