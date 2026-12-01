"""Inference-only closed-loop junction fix. Does not alter checkpoint weights."""
import collections
def topology(g):
    """Coarse physical chains. Shared tracks occur once, memberships split boundaries."""
    if hasattr(g,'_corridor_topology'):return g._corridor_topology
    n=len(g.ids);adj=[set() for _ in range(n)];members=collections.defaultdict(set)
    for a,b in g.edges.tolist():adj[a].add(b);adj[b].add(a)
    for line,(seq,loop) in enumerate(zip(g.routes,g.loops)):
        pairs=list(zip(seq,seq[1:]))
        if loop and seq[-1]!=seq[0]:pairs.append((seq[-1],seq[0]))
        for a,b in pairs:members[tuple(sorted((a,b)))].add(line)
    anchors={a for a in range(n) if len(adj[a])!=2}
    for a in range(n):
        if len(adj[a])==2:
            b,c=adj[a]
            if members[tuple(sorted((a,b)))]!=members[tuple(sorted((a,c)))]:anchors.add(a)
    remaining={tuple(sorted(e)) for e in g.edges.tolist()};chains=[]
    def walk(a,b):
        seq=[a,b];remaining.remove(tuple(sorted((a,b))))
        while b not in anchors and b!=seq[0]:
            nxt=next(x for x in adj[b] if x!=a);key=tuple(sorted((b,nxt)))
            if key not in remaining:break
            remaining.remove(key);seq.append(nxt);a,b=b,nxt
        chains.append(seq)
    for a in sorted(anchors,key=lambda i:g.ids[i]):
        for b in sorted(adj[a],key=lambda i:g.ids[i]):
            if tuple(sorted((a,b))) in remaining:walk(a,b)
    while remaining:walk(*min(remaining,key=lambda e:tuple(sorted(g.ids[i] for i in e))))
    # Split closed chains into at least three anchors, avoiding a zero-chord cycle.
    result=[]
    for seq in chains:
        if seq[0]==seq[-1]:
            body=seq[:-1];start=min(range(len(body)),key=lambda i:g.ids[body[i]])
            body=body[start:]+body[:start]
            if tuple(g.ids[i] for i in body[1:])>tuple(g.ids[i] for i in body[:0:-1]):body=[body[0]]+body[:0:-1]
            seq=body+[body[0]]
            count=len(seq)-1
            # Rotation must not turn an existing interchange into an interior
            # station: another chain still uses its original anchor position.
            cuts=sorted({0,count//3,2*count//3,count} |
                        {i for i,station in enumerate(body) if station in anchors})
            result.extend(seq[a:b+1] for a,b in zip(cuts,cuts[1:]));anchors.update(seq[i] for i in cuts)
        else:result.append(seq)
    result=[seq if g.ids[seq[0]]<g.ids[seq[-1]] else seq[::-1] for seq in result]
    represented={tuple(sorted((a,b))) for seq in result for a,b in zip(seq,seq[1:])}
    assert represented=={tuple(sorted(e)) for e in g.edges.tolist()}
    g._corridor_topology=dict(chains=result,anchors=anchors);return g._corridor_topology

