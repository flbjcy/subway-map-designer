"""Expand with strictly reconciled geographic-only graphs; preserve ambiguity."""
import argparse,collections,hashlib,json,math,re
from pathlib import Path
import torch,yaml
from .data import Graph,normalized,HELD_OUT,city_key
from .prepare_v4 import edges_for,canonical_route

ALIASES={'dongjing':'tokyo','hengbin':'yokohama','mingguwu':'nagoya','daban':'osaka','jingdu':'kyoto',
 'bali':'paris','mosike':'moscow','lutedan':'rotterdam','baxiliya':'brasilia','liyuereneilu':'rio_de_janeiro',
 'guangzhou_hanguo':'gwangju','datian':'daejeon','basailuona':'barcelona','yisitanbuer':'istanbul'}
EXCLUDED=HELD_OUT|{'xianyang','berlin','vbbregio','sanfrancisco','sanfranciscobayarea','sanjossantaclara','vienna','wien','bart'}
DEV={'barcelona','osaka','addis_ababa','st_louis'}

def build(city,ids,xy,routes,loops,colors):
    geo=torch.tensor(normalized(xy));g=Graph(city,ids,geo,geo.clone(),edges_for(routes,loops),routes,loops,colors);g.validate();return g

def baidu(path):
    d=json.loads(path.read_text());obs=collections.defaultdict(list);rawroutes=[];loops=[];colors=[]
    for line in d['routes']:
        seq=[]
        for p in line['points']:
            if p.get('st')=='true':obs[p['sid']].append(p);seq.append(p['sid'])
        if len(seq)<2:continue
        rawroutes.append(seq);loops.append(line['attributes'].get('loop')=='true' or seq[0]==seq[-1]);colors.append(line['attributes'].get('lc','0x607d8b').replace('0x','#'))
    names=list(obs);index={n:i for i,n in enumerate(names)};geo=[]
    for name,rows in obs.items():
        coords=set()
        for p in rows:
            try:
                xy=tuple(float(p[k]) for k in ['px','py'])
                if all(map(math.isfinite,xy)) and xy!=(0,0):coords.add(xy)
            except (KeyError,ValueError):pass
        assert len(coords)==1,'Missing or conflicting geographic observation'
        geo.append(next(iter(coords)))
    city=ALIASES.get(path.stem,path.stem)
    return build(city,['baidu:'+city+':'+n for n in names],geo,[[index[n] for n in r] for r in rawroutes],loops,colors)

def organic(path):
    d=yaml.safe_load(path.read_text());raw=json.loads(path.with_suffix('.geojson').read_text());names={};coords=collections.defaultdict(set)
    for value in d.get('stations') or []:
        m=re.fullmatch(r'(.*) \(([nwr]\d+)\)',value);assert m,'Malformed canonical station'
        name,uid=m.groups();assert name not in names,'Ambiguous same-name station identities';names[name]=uid
    for f in raw['features']:
        if f['geometry']['type']=='Point' and f['properties'].get('name'):
            coords[f['properties']['name']].add(tuple(f['geometry']['coordinates']))
    assert all(len(coords[n])==1 for n in names),'Missing or ambiguous canonical geography'
    ids=list(names.values());idx={uid:i for i,uid in enumerate(ids)};xy=[next(iter(coords[n])) for n in names];lat=sum(p[1] for p in xy)/len(xy)
    xy=[[lon*math.cos(math.radians(lat)),latval] for lon,latval in xy]
    routes=[];loops=[];colors=[];seen=set()
    def station(value):
        m=re.fullmatch(r'.* \(([nwr]\d+)\)',value);assert m and m[1] in idx,'Unresolved itinerary or transfer identity';return idx[m[1]]
    for line in d.get('routes') or []:
        for itinerary in (line.get('itineraries') or {}).values():
            seq=[station(s) for s in itinerary];assert len(seq)>=2 and all(a!=b for a,b in zip(seq,seq[1:]))
            loop=seq[0]==seq[-1];key=(str(line.get('ref')),canonical_route(seq,loop))
            if key in seen:continue
            seen.add(key);routes.append(seq);loops.append(loop);color=line.get('colour') or '#607d8b';colors.append(color)
    # Every explicit transfer must be represented; never silently discard one.
    for transfer in d.get('transfers') or []:
        group=[station(s) for s in transfer]
        for i,a in enumerate(group):
            for b in group[i+1:]:
                if a!=b:routes.append([a,b]);loops.append(False);colors.append('#888888')
    assert set(i for r in routes for i in r)==set(range(len(ids))),'Unrouted station'
    return build(path.stem,['osm:'+s for s in ids],xy,routes,loops,colors)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sources',type=Path,required=True);ap.add_argument('--previous',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    assert not (a.output/'manifest.json').exists(),'Frozen output exists'
    old=json.loads((a.previous/'manifest.json').read_text());m=dict(train={},validation={},paired={},audit=[],hashes={},scope='All strictly admissible collected graphs. Original five and Berlin/VBB group excluded. No approximate merges. Human references optional, not assumed optimal.')
    def save(g,key,split,paired,sources):
        g.validate();(a.output/(key+'.json')).write_text(json.dumps(g.as_dict(),ensure_ascii=False));m[split].setdefault(g.name,[]).append(key);m['paired'][key]=paired
        for p in sources:m['hashes'][str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    for split in ['train','validation']:
        for city,files in old[split].items():
            for key in files:
                p=a.previous/(key+'.json');save(Graph.from_dict(json.loads(p.read_text())),key,split,True,[p])
    for source,paths,loader in [('baidu',sorted((a.sources/'normalized/baidu').glob('*.json')),baidu),('organic',sorted((a.sources/'raw/organicmaps').glob('*.yaml')),organic)]:
        for p in paths:
            city=ALIASES.get(p.stem,p.stem) if source=='baidu' else p.stem
            if city_key(city) in EXCLUDED:
                m['audit'].append(dict(source=source,city=city,status='excluded_test_or_related'));continue
            try:
                g=loader(p);split='validation' if city in DEV else 'train'
                # Amap/Baidu aliases cannot accidentally move an existing city to dev.
                assert not (split=='train' and city in m['validation'])
                assert not (split=='validation' and city in m['train'])
                save(g,city+'__'+source+'_geo',split,False,[p,p.with_suffix('.geojson')] if source=='organic' else [p])
                m['audit'].append(dict(source=source,city=city,status='admitted_geographic_only',stations=len(g.ids)))
            except (AssertionError,ValueError,KeyError,TypeError,ZeroDivisionError) as exc:m['audit'].append(dict(source=source,city=city,status='quarantined',reason=str(exc)))
    # Shared OSM IDs force whole connected city groups to remain outside training.
    val_ids={i for fs in m['validation'].values() for f in fs for i in json.loads((a.output/(f+'.json')).read_text())['station_ids']}
    changed=True
    while changed:
        changed=False
        for city,files in list(m['train'].items()):
            ids={i for f in files for i in json.loads((a.output/(f+'.json')).read_text())['station_ids']}
            if ids&val_ids:
                m['validation'][city]=m['train'].pop(city);val_ids|=ids;changed=True
    assert not set(m['train'])&set(m['validation'])
    (a.output/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(train_cities=len(m['train']),train_records=sum(map(len,m['train'].values())),validation=list(m['validation']),admitted_unpaired=sum(r['status']=='admitted_geographic_only' for r in m['audit']),quarantined=sum(r['status']=='quarantined' for r in m['audit'])),ensure_ascii=False))

if __name__=='__main__':main()
