"""Distance matrices, MST (Kruskal, deterministic ties) and Louvain communities for Pearson and MI.
Formulas (Kitanovski et al. 2025, Eq. 9-10; Louvain weight inversion exact form is our choice):
  D_C = sqrt(2(1-C));  D_M = max(M) - M (max over whole matrix incl. diagonal);  Louvain weight w = 1/D."""
import json
from pathlib import Path
import numpy as np, pandas as pd, networkx as nx

ROOT = Path(__file__).resolve().parents[1]
MAT, OUT = ROOT / 'outputs' / 'matrices', ROOT / 'outputs' / 'networks'
OUT.mkdir(parents=True, exist_ok=True)
SEED, RESOLUTION = 671, 1.0

univ = pd.read_csv(ROOT / 'stock_universe.csv').set_index('PERMNO')
ids = pd.read_csv(ROOT / 'permno_list_2025.csv').PERMNO.tolist()
def load(name):
    m = pd.read_csv(MAT / name, index_col=0); m.index = m.index.astype(int); m.columns = m.columns.astype(int)
    assert list(m.index) == ids and list(m.columns) == ids
    return m
C, M = load('pearson_2024.csv'), load('mi_2024.csv')

D = {'pearson': np.sqrt(2 * (1 - C.clip(upper=1.0))),
     'mi': (M.to_numpy().max() - M).abs()}
for k, d in D.items():
    a = d.to_numpy().copy(); np.fill_diagonal(a, 0)
    d.loc[:, :] = a
    assert np.allclose(a, a.T) and (a >= 0).all() and np.allclose(np.diag(a), 0)
    off = a[~np.eye(len(ids), dtype=bool)]
    assert (off > 0).all(), f'zero off-diagonal distance in {k}'
    d.to_csv(OUT / f'distance_{k}_2024.csv', index_label='PERMNO')

def kruskal(dist):
    parent = {p: p for p in ids}
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    edges = sorted(((round(dist.loc[a, b], 12), a, b) for i, a in enumerate(ids) for b in ids[i+1:]))  # ties -> (PERMNO a, b)
    tree = []
    for w, a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb: parent[ra] = rb; tree.append((min(a, b), max(a, b), float(dist.loc[a, b])))
    return tree

results, summary = {}, {}
for k in D:
    tree = kruskal(D[k])
    G = nx.Graph(); G.add_nodes_from(ids)
    for a, b, w in tree: G.add_edge(a, b, distance=w, similarity=1.0 / w)
    assert G.number_of_edges() == len(ids) - 1 and nx.is_connected(G) and nx.is_tree(G)
    # cross-check against networkx MST total weight
    full = nx.Graph((a, b, {'weight': D[k].loc[a, b]}) for i, a in enumerate(ids) for b in ids[i+1:])
    assert np.isclose(sum(d['distance'] for *_, d in G.edges(data=True)),
                      nx.minimum_spanning_tree(full).size(weight='weight'))
    comms = nx.community.louvain_communities(G, weight='similarity', resolution=RESOLUTION, seed=SEED)
    comms = sorted(comms, key=lambda s: (-len(s), min(s)))        # label 0 = largest community
    label = {p: i for i, s in enumerate(comms) for p in s}
    assert set(label) == set(ids)
    mod = nx.community.modularity(G, comms, weight='similarity')
    pd.DataFrame([{'PERMNO': a, 'PERMNO_b': b, 'distance': w, 'similarity': 1 / w} for a, b, w in tree]
                 ).rename(columns={'PERMNO': 'source', 'PERMNO_b': 'target'}).to_csv(OUT / f'mst_edges_{k}_2024.csv', index=False)
    cm = pd.DataFrame({'PERMNO': ids, 'community': [label[p] for p in ids]})
    cm = cm.join(univ[['Ticker', 'IssuerNm', 'division']], on='PERMNO')
    cm['mst_degree'] = [G.degree(p) for p in cm.PERMNO]
    cm.to_csv(OUT / f'communities_{k}_2024.csv', index=False)
    results[k] = (G, label)
    summary[k] = {'n_edges': G.number_of_edges(), 'mst_total_distance': sum(w for *_, w in tree),
                  'n_communities': len(comms), 'sizes': [len(s) for s in comms], 'modularity': mod}
    print(k, summary[k])

ea = {frozenset(e) for e in results['pearson'][0].edges}; eb = {frozenset(e) for e in results['mi'][0].edges}
summary['edge_overlap'] = {'common': len(ea & eb), 'union': len(ea | eb), 'jaccard': len(ea & eb) / len(ea | eb)}
print(summary['edge_overlap'])
json.dump({'formulas': {'pearson': 'sqrt(2(1-C))', 'mi': 'max(M)-M, max over full matrix incl. diagonal',
                        'louvain_weight': '1/distance (author choice; paper only says inverted)'},
           'mst': 'Kruskal, ties by (distance rounded to 1e-12, PERMNO a, PERMNO b)',
           'louvain': {'library': 'networkx ' + nx.__version__, 'resolution': RESOLUTION, 'seed': SEED,
                       'labels': 'community 0 = largest; labels are not comparable across methods'},
           'summary': summary}, open(OUT / 'network_params_2024.json', 'w'), indent=2)
