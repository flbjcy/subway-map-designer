"""Fail-closed, source-versioned human-layout curation. Never infers geographic pairs."""
import argparse, collections, hashlib, json, math, re
from pathlib import Path
import torch
from .data import Graph, normalized, city_key, HELD_OUT
from .prepare_v4 import edges_for
from .losses import proper_crossings, cross

ALIASES = {'wienn':'vienna','wien':'vienna','saintlouis':'stlouis','bart':'sanfrancisco',
 'sanfranciscobayarea':'sanfrancisco','bayarea':'sanfrancisco','lisboa':'lisbon','milano':'milan',
 'roma':'rome','mexico':'mexicocity','newyork':'newyorkcity','jerseycity':'newyorkcity',
 'taibei':'taipei','xianggang':'hongkong','huhehaote':'hohhot','nurnberg':'nuremberg'}
RESERVED=HELD_OUT|{'berlin','vbbregio','xianyang'}
# Fixed before new quality results or any v8 training. Apply to EVERY source.
DEV={'vienna','sanfrancisco','barcelona','osaka','addisababa','stlouis',
     'london','paris','chicago','singapore','toronto'}
def group(name):
    key=city_key(name)
    return ALIASES.get(key,key)

def trails(edges):
    """Lossless maximal nonbranching decomposition, including pure cycles."""
    remaining={tuple(sorted(e)) for e in edges};adj=collections.defaultdict(set)
    for a,b in remaining:adj[a].add(b);adj[b].add(a)
    result=[]
    def walk(a,b):
        seq=[a,b];remaining.remove(tuple(sorted((a,b))))
        while len(adj[b])==2 and b!=seq[0]:
            nxt=next(x for x in adj[b] if x!=a);key=tuple(sorted((b,nxt)))
            if key not in remaining:break
            remaining.remove(key);seq.append(nxt);a,b=b,nxt
        result.append(seq)
    for a in sorted(adj):
        if len(adj[a])!=2:
            for b in sorted(adj[a]):
                if tuple(sorted((a,b))) in remaining:walk(a,b)
    while remaining:walk(*min(remaining))
    assert {tuple(sorted(e)) for r in result for e in zip(r,r[1:])}=={tuple(sorted(e)) for e in edges}
    return result

def ametro(path, scheme):
    index=json.loads(path.read_text());root=path.parent;d=json.loads((root/scheme['file']).read_text())
    assert scheme.get('root'), 'not a full-network root drawing'
    assert not any(x in str(index['transport_types']).lower() for x in ['троллей','автобус']), 'non-rail source scope'
    transport={};transfers=set();sources=[path,root/scheme['file']]
    for spec in index['transports']:
        if spec['name'] not in scheme['transports']:continue
        p=root/spec['file'];t=json.loads(p.read_text());sources.append(p)
        for line in t['lines']:
            assert line['name'] not in transport, 'ambiguous transport line name'
            transport[line['name']]=line
        transfers.update(tuple(sorted(x[:2])) for x in t['transfers'])
    coords={};names={};line_edges=[];paths=[];seen=set()
    for line in d['lines']:
        name=line['name'];assert name in transport,'missing route metadata'
        assert name not in seen,'duplicate drawing line';seen.add(name);t=transport[name]
        assert {s['uid'] for s in line['stations']}=={s[0] for s in t['stations']},'station coverage mismatch'
        named={s[0]:s[1] for s in t['stations']}
        se={tuple(sorted(x[:2])) for x in line['segments']};te={tuple(sorted(x[:2])) for x in t['segments']}
        assert se==te,'connection coverage mismatch'
        for s in line['stations']:
            uid=s['uid'];xy=s['coord']
            assert s.get('is_working',True),'inactive/future station in drawing'
            assert s['name']==named[uid],'station identity label mismatch'
            assert uid not in coords or coords[uid]==xy,'conflicting platform coordinates'
            assert len(xy)==2 and all(math.isfinite(x) for x in xy),'invalid coordinates'
            coords[uid]=xy;names[uid]=s['name']
        line_edges.append((se,'#'+line['line_color'].lstrip('#')))
        for a,b,p,*active in line['segments']:
            assert not active or active[0],'inactive/future segment'
            assert len(p)>=2 and all(len(x)==2 and all(math.isfinite(v) for v in x) for x in p),'invalid path'
            def dist(x,y):return math.dist(x,y)
            if dist(p[0],coords[a])+dist(p[-1],coords[b])>dist(p[-1],coords[a])+dist(p[0],coords[b]):p=p[::-1]
            assert dist(p[0],coords[a])<=1 and dist(p[-1],coords[b])<=1,'path does not reach its stations'
            paths.append((a,b,p))
    assert seen==set(transport),'whole drawing omits transport routes'
    assert len(coords)>=2,'empty or singleton drawing'
    assert all(a in coords and b in coords for a,b in transfers),'unlocated transfer'
    drawn_transfers={tuple(sorted(x[:2])) for x in d['transfers']}
    assert drawn_transfers<=transfers,'drawing invents a transfer'
    # Hidden transfers are valid only if the platform glyphs coincide.
    assert all(coords[a]==coords[b] for a,b in transfers-drawn_transfers),'missing visible transfer'
    parent={a:a for a in coords}
    def find(a):
        while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
        return a
    for a,b in transfers:
        if coords[a]==coords[b]:parent[find(b)]=find(a)
    roots=sorted({find(a) for a in coords});ix={a:i for i,a in enumerate(roots)};mapping={a:ix[find(a)] for a in coords}
    aliases=[[str(a) for a in coords if mapping[a]==i] for i in range(len(roots))]
    xy=torch.tensor(normalized([[coords[a][0],-coords[a][1]] for a in roots]));routes=[];colors=[]
    for es,col in line_edges:
        es={(mapping[a],mapping[b]) for a,b in es};assert all(a!=b for a,b in es),'collapsed track edge'
        rr=trails(es);routes+=rr;colors += [col]*len(rr)
    track_count=len(routes);tr=sorted({tuple(sorted((mapping[a],mapping[b]))) for a,b in transfers if mapping[a]!=mapping[b]})
    routes += [list(e) for e in tr];colors+=['#999999']*len(tr)
    g=Graph(group(root.name),[f'ametro:{index["city_id"]}:{"+".join(aa)}' for aa in aliases],xy.clone(),xy,edges_for(routes,[False]*len(routes)),routes,[False]*len(routes),colors);g.validate()
    length=aligned=0.
    for _,_,p in paths:
        for a,b in zip(p,p[1:]):
            dx,dy=b[0]-a[0],b[1]-a[1];v=math.hypot(dx,dy);length+=v
            if abs((math.degrees(math.atan2(dy,dx))+22.5)%45-22.5)<=5:aligned+=v
    meta=dict(source='ametro_pmetro',source_city=root.name,city_id=index['city_id'],paired=False,
              track_route_count=track_count,transfer_edges=tr,platform_aliases=aliases,
              path_axis_fraction=aligned/max(length,1e-9),source_files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
              snapshot='Archival source snapshot; timestamp is packaging time, not network validity date',
              matching='Complete station IDs/names, per-line undirected connections, transfers, and path endpoints reconciled within source snapshot')
    return g,meta

def quality(g,meta):
    n=len(g.ids);q=g.target;route_count=meta.get('track_route_count',len(g.routes));routes=g.routes[:route_count]
    edges=edges_for(routes,g.loops[:route_count]);v=q[edges[:,1]]-q[edges[:,0]];length=v.norm(dim=-1)
    error=((torch.atan2(v[:,1],v[:,0])*180/math.pi+22.5)%45-22.5).abs()
    gaps=[];turns=[]
    for seq,loop in zip(routes,g.loops[:route_count]):
        if loop and seq[0]!=seq[-1]:seq=seq+[seq[0],seq[1]]
        a=q[seq[1:]]-q[seq[:-1]];l=a.norm(dim=-1)
        if len(l)>1:
            gaps.extend(((l[1:]-l[:-1]).abs()/(l[1:]+l[:-1]).clamp_min(1e-8)).tolist())
            cos=(a[1:]*a[:-1]).sum(-1)/(l[1:]*l[:-1]).clamp_min(1e-8);turns.extend((cos.clamp(-1,1).acos()*180/math.pi).tolist())
    # Explicit transfers may share positions, unrelated station identities may not.
    allowed=torch.eye(n,dtype=torch.bool)
    for a,b in meta.get('transfer_edges',[]):allowed[a,b]=allowed[b,a]=True
    distance=torch.cdist(q,q);collision=int(((distance<.002)&~allowed).triu(1).sum())
    u,v=edges.T
    nonincident=(u[:,None]!=u[None,:])&(u[:,None]!=v[None,:])&(v[:,None]!=u[None,:])&(v[:,None]!=v[None,:])
    crossings=int((proper_crossings(q[u,None],q[v,None],q[u][None],q[v][None])&nonincident).triu(1).sum())
    direction=q[v]-q[u];unit=direction/direction.norm(dim=-1,keepdim=True).clamp_min(1e-8)
    c=q[u][None]-q[u,None];d=q[v][None]-q[u,None]
    collinear=(cross(unit[:,None],c).abs()<1e-5)&(cross(unit[:,None],d).abs()<1e-5)
    tc=(c*unit[:,None]).sum(-1);td=(d*unit[:,None]).sum(-1)
    overlap=(torch.minimum(torch.maximum(tc,td),length[:,None])-torch.maximum(torch.minimum(tc,td),torch.zeros_like(tc)))>1e-5
    overlapping=int((collinear&overlap&nonincident).triu(1).sum())
    m=dict(stations=n,track_routes=route_count,axis_fraction=float((error<=5).float().mean()),mean_axis_error=float(error.mean()),
           mean_gap_mismatch=sum(gaps)/max(1,len(gaps)),sharp_turn_fraction=sum(x>10 for x in turns)/max(1,len(turns)),
           reversals=sum(x>135 for x in turns),collapsed_edges=int((length<1e-5).sum()),unrelated_station_collisions=collision,
           chord_crossings=crossings,unrelated_edge_overlaps=overlapping,path_axis_fraction=meta.get('path_axis_fraction'))
    reasons=[]
    for bad,reason in [(n<15,'too few stations'),(m['axis_fraction']<.85,'insufficient station-segment alignment'),
       (meta.get('path_axis_fraction',1)<.90,'insufficient drawn-path alignment'),
       (m['mean_gap_mismatch']>.30,'irregular local station gaps'),(m['sharp_turn_fraction']>.35,'excessive station-level bending'),
       (m['reversals']>0,'route reversals'),(m['collapsed_edges']>0,'collapsed connections'),
       (collision>0,'unrelated coincident stations'),(overlapping>0,'unrelated overlapping track segments'),(crossings>0,'unverified chord crossings')]:
        if bad:reasons.append(reason)
    return m,reasons

def motifs(g,meta):
    """Induced local subgraphs. All internal connections retained; boundary cuts explicit."""
    n=len(g.ids)
    if n<35:return
    adj=[set() for _ in range(n)]
    for a,b in g.edges.tolist():adj[a].add(b);adj[b].add(a)
    # Spread roots through source station order, with junctions represented.
    roots=sorted(set(list(range(0,n,max(1,n//6)))+[i for i in range(n) if len(adj[i])>=3][::max(1,n//20)]))[:14]
    seen=set()
    for root in roots:
        nodes={root};front={root}
        for _ in range(5):
            nxt={b for a in front for b in adj[a]}-nodes
            if len(nodes|nxt)>48:break
            nodes|=nxt;front=nxt
        order=sorted(nodes);key=tuple(order)
        if len(order)<15 or key in seen or len(order)==n:continue
        seen.add(key);ix={v:i for i,v in enumerate(order)};routes=[];colors=[]
        for seq,color,loop in zip(g.routes,g.colors,g.loops):
            pairs=list(zip(seq,seq[1:]))
            if loop and seq[-1]!=seq[0]:pairs.append((seq[-1],seq[0]))
            es=[(ix[a],ix[b]) for a,b in pairs if a in nodes and b in nodes]
            if es:rr=trails(es);routes+=rr;colors += [color]*len(rr)
        xy=torch.tensor(normalized(g.target[order]));gg=Graph(g.name,[g.ids[i] for i in order],xy.clone(),xy,edges_for(routes,[False]*len(routes)),routes,[False]*len(routes),colors);gg.validate()
        mm=dict(meta,paired=False,kind='local_induced_motif',parent_station_ids=g.ids,boundary_station_ids=[g.ids[i] for i in order if adj[i]-nodes],
                transfer_edges=[[ix[a],ix[b]] for a,b in meta.get('transfer_edges',[]) if a in nodes and b in nodes])
        mm.pop('track_route_count',None);mm.pop('path_axis_fraction',None)
        yield str(root),gg,mm

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sources',type=Path,required=True);ap.add_argument('--previous',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    assert not (a.output/'manifest.json').exists(),'Frozen dataset exists'
    a.output.mkdir(parents=True,exist_ok=True);audit=[];manifest=dict(train={},validation={},records={},reserved=sorted(RESERVED),development=sorted(DEV),
      gate_version=1,scope='Human layout prior. Historical aMetro drawings are NOT geographic pairs; Amap/Baidu/OMM retain verified internal pairs. Rejected inputs never enter the training directory. Raw files retained separately for audit.')
    def admit(g,meta,key):
        city=group(g.name);g.name=city
        if city in RESERVED:audit.append(dict(key=key,city=city,status='excluded_reserved'));return
        metrics,reasons=quality(g,meta);row=dict(key=key,city=city,metrics=metrics,status='rejected' if reasons else 'candidate',reasons=reasons);audit.append(row)
        if reasons:return
        data=g.as_dict();data['human_metadata']=meta;filename=key+'.json';(a.output/filename).write_text(json.dumps(data,ensure_ascii=False))
        split='validation' if city in DEV else 'train';manifest[split].setdefault(city,[]).append(key)
        manifest['records'][key]=dict(city=city,split=split,source=meta['source'],kind=meta.get('kind','full_network'),paired=meta['paired'],metrics=metrics,sha256=hashlib.sha256((a.output/filename).read_bytes()).hexdigest(),visual_review='pending')
    old=json.loads((a.previous/'manifest.json').read_text())
    for split in ['train','validation']:
        for city,keys in old[split].items():
            for key in keys:
                p=a.previous/(key+'.json');g=Graph.from_dict(json.loads(p.read_text()));admit(g,dict(source=key.split('__')[-1],paired=True,source_files={str(p):hashlib.sha256(p.read_bytes()).hexdigest()}),key)
    for path in sorted((a.sources/'raw/ametro').glob('*/index.json')):
        city=group(path.parent.name)
        if city in RESERVED:continue
        idx=json.loads(path.read_text())
        for scheme in idx['schemes']:
            if not scheme.get('root'):continue
            key='ametro__'+city_key(path.parent.name)+'__'+city_key(Path(scheme['file']).stem)
            try:
                g,meta=ametro(path,scheme);admit(g,meta,key)
                for suffix,gg,mm in motifs(g,meta):admit(gg,mm,key+'__motif'+suffix)
            except (AssertionError,ValueError,KeyError,TypeError) as e:audit.append(dict(key=key,city=city,status='rejected_integrity',reasons=[str(e)]))
    assert not set(manifest['train'])&set(manifest['validation'])
    # Further semantic city identity reconciliation and visual gate happen before freeze.
    manifest['launch_ready']=False
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
    (a.output/'audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False))
    print(json.dumps(dict(train_cities=len(manifest['train']),validation_cities=list(manifest['validation']),records=len(manifest['records']),status=dict(collections.Counter(x['status'] for x in audit))),indent=2))

if __name__=='__main__':main()
