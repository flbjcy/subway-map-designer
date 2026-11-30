"""Conservative multi-reference pilot dataset; no approximate station merges."""
import argparse, collections, hashlib, json, math
from pathlib import Path
import xml.etree.ElementTree as ET
import torch
from .data import Graph, normalized, ensure_allowed

def edges_for(routes, loops):
    out=set()
    for r,loop in zip(routes,loops):
        pairs=list(zip(r,r[1:]))
        if loop and r[0]!=r[-1]:pairs.append((r[-1],r[0]))
        out.update(tuple(sorted(e)) for e in pairs)
    return torch.tensor(sorted(out),dtype=torch.long)

def canonical_route(seq,loop):
    seq=tuple(seq)
    if loop:
        if seq[0]==seq[-1]:seq=seq[:-1]
        return min(s[i:]+s[:i] for s in [seq,seq[::-1]] for i in range(len(s)))
    return min(seq,seq[::-1])

def omm(root,city):
    directory=root/'raw/openmetromaps'/city
    stem='sbahn-' if city=='stuttgart' else ''
    paths=[directory/(stem+n+'.omm') for n in ['geographic','schematic']]
    a,b=[ET.parse(p).getroot() for p in paths]
    ast={s.attrib['name']:s.attrib for s in a.find('stations')}
    bst={s.attrib['name']:s.attrib for s in b.find('stations')}
    assert ast==bst,'Station metadata mismatch'
    def lines(x):return [(l.attrib,[s.attrib['station'] for s in l]) for l in x.find('lines')]
    assert lines(a)==lines(b),'Route mismatch'
    view=b.find('view'); positions={s.attrib['name']:(float(s.attrib['x']),-float(s.attrib['y'])) for s in view.findall('station')}
    assert set(positions)==set(ast)
    ids=list(ast);ix={n:i for i,n in enumerate(ids)}
    lat0=sum(float(s['lat']) for s in ast.values())/len(ast)
    geo=normalized([[float(s['lon'])*math.cos(math.radians(lat0)),float(s['lat'])] for s in ast.values()])
    routes=[[ix[n] for n in seq] for _,seq in lines(a)];loops=[attrs.get('circular')=='true' for attrs,_ in lines(a)]
    g=Graph(city,[city+':'+n for n in ids],torch.tensor(geo),torch.tensor(normalized([positions[n] for n in ids])),edges_for(routes,loops),routes,loops,[attrs['color'] for attrs,_ in lines(a)])
    g.validate();return g,paths

def main():
    p=argparse.ArgumentParser();p.add_argument('--sources',type=Path,required=True);p.add_argument('--amap',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'manifest.json').exists():raise RuntimeError('Do not overwrite a frozen dataset')
    train={};validation={};audit=[];hashes={}
    def save(g,name,bank,source_paths):
        ensure_allowed(g.name);g.validate();(a.output/(name+'.json')).write_text(json.dumps(g.as_dict(),ensure_ascii=False))
        bank.setdefault(g.name,[]).append(name)
        for path in source_paths:hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    original=json.loads((a.amap/'split.json').read_text())
    for city in original['train']:
        path=a.amap/(city+'.json');g=Graph.from_dict(json.loads(path.read_text()));save(g,city+'__amap',train,[path])
        bp=a.sources/'normalized/baidu'/(('hongkong' if city=='xianggang' else city)+'.json')
        if not bp.exists():continue
        try:
            amap=json.loads((a.sources/'normalized/amap'/(city+'.json')).read_text())
            names={n['key']:n['observations'][0]['name'] for n in amap['nodes']}
            assert len(set(names.values()))==len(g.ids),'Ambiguous same-name Amap station'
            index={names[k]:i for i,k in enumerate(g.ids)}
            bd=json.loads(bp.read_text());obs=collections.defaultdict(list);broutes=[];bloops=[]
            for line in bd['routes']:
                seq=[]
                for q in line['points']:
                    if q.get('st')=='true':obs[q['sid']].append(q);seq.append(q['sid'])
                if len(seq)>=2:broutes.append(seq);bloops.append(line['attributes'].get('loop')=='true' or seq[0]==seq[-1])
            assert set(obs)==set(index),'Station coverage differs'
            pos={}
            for name,rows in obs.items():
                xy={(float(q['x']),-float(q['y'])) for q in rows}
                assert len(xy)==1,'Multiple drawing positions at one station'
                pos[name]=next(iter(xy))
            broutes=[[index[n] for n in r] for r in broutes]
            assert {canonical_route(r,l) for r,l in zip(broutes,bloops)}=={canonical_route(r,l) for r,l in zip(g.routes,g.loops)},'Route sequences differ'
            assert torch.equal(edges_for(broutes,bloops),g.edges.sort(-1).values[torch.argsort(g.edges.sort(-1).values[:,0]*len(g.ids)+g.edges.sort(-1).values[:,1])]),'Edges differ'
            target=torch.tensor(normalized([pos[names[k]] for k in g.ids]))
            bg=Graph(g.name,g.ids,g.geo,target,g.edges,g.routes,g.loops,g.colors)
            save(bg,city+'__baidu',train,[bp]);audit.append(dict(city=city,status='accepted_second_reference',matching='unique exact station names plus complete route and edge equality; geography retained from Amap'))
        except (AssertionError,KeyError,ValueError) as exc:audit.append(dict(city=city,status='quarantined',reason=str(exc)))
    for city in ['stuttgart','bart','vienna']:
        g,paths=omm(a.sources,city);save(g,city+'__omm',train if city=='stuttgart' else validation,paths)
    assert not set(train)&set(validation)
    trainids={i for city in train for f in train[city] for i in json.loads((a.output/(f+'.json')).read_text())['station_ids']}
    validids={i for city in validation for f in validation[city] for i in json.loads((a.output/(f+'.json')).read_text())['station_ids']}
    assert not trainids&validids
    manifest=dict(train=train,validation=validation,source_hashes=hashes,baidu_audit=audit,reserved_test=['beijing','boston','wuxi','macau','xian'],fresh_test_group=['berlin','vbb-regio'],scope='Pilot only. BART and Vienna unseen by v3 pretraining. Berlin/VBB excluded as a related fresh test group. Amap overlap groups all remain in training. Human maps are snapshots, not certified current operator coverage.')
    (a.output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(train_cities=len(train),train_references=sum(map(len,train.values())),validation=list(validation),accepted_baidu=[r['city'] for r in audit if r['status'].startswith('accepted')]),ensure_ascii=False))

def load_bank(directory,split):
    directory=Path(directory);m=json.loads((directory/'manifest.json').read_text())
    return {city:[Graph.from_dict(json.loads((directory/(name+'.json')).read_text())) for name in names] for city,names in m[split].items()}

if __name__=='__main__':main()
