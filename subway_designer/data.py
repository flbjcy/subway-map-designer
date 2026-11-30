"""Versioned graph samples, padded batches, and city-grouped data preparation."""
from __future__ import annotations
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
import torch

HELD_OUT = {"boston", "beijing", "peking", "wuxi", "macau", "macao", "aomen", "xian"}

def city_key(name):
    return re.sub(r"[^a-z]", "", name.lower())

def ensure_allowed(name):
    if city_key(name) in HELD_OUT:
        raise ValueError(f"Reserved test city cannot enter development data: {name}")

def normalized(x):
    x = torch.as_tensor(x, dtype=torch.float32)
    center = (x.amax(0) + x.amin(0)) / 2
    scale = (x.amax(0) - x.amin(0)).max()
    if scale <= 0 or not torch.isfinite(x).all():
        raise ValueError("Invalid or collapsed source coordinates")
    return ((x - center) / scale * 1.7).tolist()

@dataclass
class Graph:
    name: str
    ids: list[str]
    geo: torch.Tensor
    target: torch.Tensor
    edges: torch.Tensor
    routes: list[list[int]]
    loops: list[bool]
    colors: list[str]

    @classmethod
    def from_dict(cls, d):
        ensure_allowed(d['city'])
        g = cls(d['city'], d['station_ids'], torch.tensor(d['geo'], dtype=torch.float32),
                torch.tensor(d['target'], dtype=torch.float32),
                torch.tensor(d['edges'], dtype=torch.long).reshape(-1, 2),
                d['routes'], d['loops'], d['colors'])
        g.validate()
        return g

    def validate(self):
        n = len(self.ids)
        assert n >= 2 and len(set(self.ids)) == n
        assert self.geo.shape == self.target.shape == (n, 2)
        assert torch.isfinite(self.geo).all() and torch.isfinite(self.target).all()
        assert self.edges.numel() and self.edges.min() >= 0 and self.edges.max() < n
        assert not (self.edges[:, 0] == self.edges[:, 1]).any()
        assert len(self.routes) == len(self.loops) == len(self.colors)
        expected = set()
        for seq, loop in zip(self.routes, self.loops):
            assert len(seq) >= 2 and all(0 <= i < n for i in seq)
            pairs = list(zip(seq, seq[1:]))
            if loop and seq[-1] != seq[0]:
                pairs.append((seq[-1], seq[0]))
            expected.update(tuple(sorted(p)) for p in pairs)
        actual = {tuple(sorted(e)) for e in self.edges.tolist()}
        assert actual == expected, "Route topology and edge list disagree"

    def as_dict(self):
        return dict(city=self.name, station_ids=self.ids, geo=self.geo.tolist(),
                    target=self.target.tolist(), edges=self.edges.tolist(), routes=self.routes,
                    loops=self.loops, colors=self.colors)

    def permuted(self, order):
        order = torch.as_tensor(order, dtype=torch.long)
        inv = torch.argsort(order)
        return Graph(self.name, [self.ids[i] for i in order], self.geo[order], self.target[order],
                     inv[self.edges], [[int(inv[i]) for i in r] for r in self.routes],
                     self.loops, self.colors)


def collate(graphs, device="cpu"):
    b, n = len(graphs), max(len(g.ids) for g in graphs)
    geo = torch.zeros(b, n, 2)
    target = torch.zeros_like(geo)
    valid = torch.zeros(b, n, dtype=torch.bool)
    features = torch.zeros(b, n, 5)
    adjacency = torch.zeros(b, n, n)
    same_route = torch.zeros_like(adjacency)
    for k, g in enumerate(graphs):
        m = len(g.ids)
        geo[k, :m], target[k, :m], valid[k, :m] = g.geo, g.target, True
        a, z = g.edges.T
        adjacency[k, a, z] = adjacency[k, z, a] = 1
        memberships = torch.zeros(m)
        # Route identities are local relations, never global city-specific embeddings.
        seen = set()
        for seq in g.routes:
            key = tuple(sorted(set(seq)))
            if key in seen:
                continue
            seen.add(key)
            idx = torch.tensor(key)
            same_route[k][idx[:, None], idx[None, :]] = 1
            memberships[idx] += 1
        degree = adjacency[k, :m, :m].sum(-1)
        features[k, :m] = torch.cat([g.geo, torch.log1p(degree)[:, None],
                                     torch.log1p(memberships)[:, None], (degree >= 3).float()[:, None]], -1)
    return {key: value.to(device) for key, value in dict(geo=geo, target=target, valid=valid,
            features=features, adjacency=adjacency, same_route=same_route).items()}


def load_split(data_dir, split):
    manifest = json.loads((Path(data_dir) / "split.json").read_text())
    if split not in {"train", "validation"}:
        raise ValueError("Only development splits are supported by this loader")
    names = manifest[split]
    for name in names:
        ensure_allowed(name)
    return [Graph.from_dict(json.loads((Path(data_dir) / f"{name}.json").read_text())) for name in names]


def prepare_amap(source, output):
    """Admit only internally consistent snapshots. This is not operator validation."""
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    audit = json.loads((source / "audits/amap_summary.json").read_text())
    all_names = {r['city'] for r in audit}
    for name in all_names:
        ensure_allowed(name)
    # Components built BEFORE quality filtering, preventing indirect split leakage.
    parent = {n: n for n in all_names}
    def find(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n
    for r in json.loads((source / 'audits/cross_city_overlap.json').read_text()):
        a, b = find(r['city_a']), find(r['city_b'])
        parent[max(a, b)] = min(a, b)
    accepted, excluded, sources = [], [], {}
    for report in audit:
        name = report['city']
        if report['status'] != 'internally_consistent_coordinate_pairs':
            excluded.append(dict(city=name, reason='unresolved source consistency issues'))
            continue
        p = source / 'normalized/amap' / f'{name}.json'
        d = json.loads(p.read_text())
        nodes = d['nodes']
        ids = [x['key'] for x in nodes]
        index = {key: i for i, key in enumerate(ids)}
        geo, target = [], []
        lat0 = sum(x['observations'][0]['geographic_lonlat'][1] for x in nodes) / len(nodes)
        for node in nodes:
            obs = node['observations']
            # No averaging inconsistent coordinates and no approximate station merges.
            for field in ['geographic_lonlat', 'schematic_xy', 'name']:
                assert len({json.dumps(o[field]) for o in obs}) == 1
            lon, lat = obs[0]['geographic_lonlat']
            geo.append([lon * math.cos(math.radians(lat0)), lat])
            x, y = obs[0]['schematic_xy']
            target.append([x, -y])
        graph = dict(city=name, station_ids=ids, geo=normalized(geo), target=normalized(target),
                     edges=[[index[e['source']], index[e['target']]] for e in d['edges']],
                     routes=[[index[s] for s in r['stations']] for r in d['routes']],
                     loops=[r['loop'] for r in d['routes']],
                     colors=['#' + r['color'].lstrip('#') for r in d['routes']])
        Graph.from_dict(graph)
        (output / f'{name}.json').write_text(json.dumps(graph, ensure_ascii=False))
        sources[name] = hashlib.sha256(p.read_bytes()).hexdigest()
        accepted.append(name)
    # Fixed, predeclared validation selection. Includes one large network, rings/branches,
    # and different network sizes; all overlapping city partners stay with their group.
    validation_seeds = {'shenzhen', 'hangzhou', 'tianjin', 'nanning', 'taibei', 'wuhu'}
    validation_groups = {find(n) for n in validation_seeds if n in parent}
    train = sorted(n for n in accepted if find(n) not in validation_groups)
    validation = sorted(n for n in accepted if find(n) in validation_groups)
    assert train and validation and not ({find(n) for n in train} & {find(n) for n in validation})
    split = dict(train=train, validation=validation, excluded=excluded,
                 reserved_test_cities=sorted(HELD_OUT), source_sha256=sources,
                 geographic_crs='Amap native expected GCJ-02; no OSM alignment used',
                 normalization='Independent isotropic bounding-box normalization to [-0.85,0.85], y upward',
                 grouping={n: find(n) for n in accepted},
                 scope='Exploratory station-position training on internally consistent Amap snapshots. No claim of independent operator validation.')
    (output / 'split.json').write_text(json.dumps(split, ensure_ascii=False, indent=2))
    return split
