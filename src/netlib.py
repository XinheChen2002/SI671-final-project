"""Reusable network pipeline: log returns -> Pearson/MI -> distance -> MST (Kruskal) -> Louvain. Same rules as build_networks.py."""
import numpy as np, pandas as pd, networkx as nx
N_BINS, SEED, RESOLUTION = 5, 671, 1.0

def _bins(x):
    for k in range(N_BINS, 1, -1):
        try:
            b = pd.qcut(x, k, labels=False, duplicates='drop')
            if b.nunique() == k: return b.to_numpy()
        except ValueError: pass
    return np.zeros(len(x), int)

def mi_matrix(logret):
    ids = list(logret.columns); lab = {p: _bins(logret[p]) for p in ids}
    def mi(a, b):
        j = np.zeros((a.max() + 1, b.max() + 1)); np.add.at(j, (a, b), 1); j /= j.sum()
        pa, pb = j.sum(1, keepdims=True), j.sum(0, keepdims=True); nz = j > 0
        return float((j[nz] * np.log(j[nz] / (pa @ pb)[nz])).sum())
    m = pd.DataFrame(0.0, index=ids, columns=ids)
    for i, p in enumerate(ids):
        for q in ids[i:]: m.loc[p, q] = m.loc[q, p] = mi(lab[p], lab[q])
    return m

def distances(C, M):
    Dc = np.sqrt(2 * (1 - C.clip(upper=1.0))); Dm = (M.to_numpy().max() - M).abs()
    for d in (Dc, Dm):
        a = d.to_numpy().copy(); np.fill_diagonal(a, 0); d.loc[:, :] = a
    return Dc, Dm

def kruskal(dist):
    ids = list(dist.index); parent = {p: p for p in ids}
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    out = []
    for w, a, b in sorted((round(dist.loc[a, b], 12), a, b) for i, a in enumerate(ids) for b in ids[i+1:]):
        ra, rb = find(a), find(b)
        if ra != rb: parent[ra] = rb; out.append((min(a, b), max(a, b), float(dist.loc[a, b])))
    return out

def louvain(dist, seed=SEED):
    tree = kruskal(dist); G = nx.Graph(); G.add_nodes_from(dist.index)
    for a, b, w in tree: G.add_edge(a, b, distance=w, similarity=1 / w)
    assert nx.is_tree(G)
    comms = sorted(nx.community.louvain_communities(G, weight='similarity', resolution=RESOLUTION, seed=seed),
                   key=lambda s: (-len(s), min(s)))
    return pd.Series({p: i for i, s in enumerate(comms) for p in s}).sort_index(), G

def pipeline(logret):
    C = logret.corr(); M = mi_matrix(logret); Dc, Dm = distances(C, M)
    return {'pearson': louvain(Dc), 'mi': louvain(Dm)}
