"""Figures for the 2024 network comparison (Pearson vs MI)."""
from pathlib import Path
import numpy as np, pandas as pd, networkx as nx
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
NET, MAT = ROOT / 'outputs' / 'networks', ROOT / 'outputs' / 'matrices'
FIG = ROOT / 'outputs' / 'figures'; FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})
METHODS = {'pearson': 'Pearson', 'mi': 'Mutual information'}
comm = {k: pd.read_csv(NET / f'communities_{k}_2024.csv').set_index('PERMNO') for k in METHODS}
edges = {k: pd.read_csv(NET / f'mst_edges_{k}_2024.csv') for k in METHODS}
G = {k: nx.from_pandas_edgelist(edges[k], 'source', 'target') for k in METHODS}
tick = comm['pearson'].Ticker
PAL = list(plt.get_cmap('tab20').colors)

# shared layout: spring layout on the union of both MSTs, fixed seed
U = nx.compose(G['pearson'], G['mi'])
pos = nx.spring_layout(U, seed=671, k=0.35, iterations=300)
common = {frozenset(e) for e in G['pearson'].edges} & {frozenset(e) for e in G['mi'].edges}

# 1) networks, same node positions
fig, axes = plt.subplots(1, 2, figsize=(17, 8.5))
for ax, k in zip(axes, METHODS):
    g, c = G[k], comm[k]
    ec = ['#222' if frozenset(e) in common else '#bbb' for e in g.edges]
    ew = [1.6 if frozenset(e) in common else 0.8 for e in g.edges]
    nx.draw_networkx_edges(g, pos, ax=ax, edge_color=ec, width=ew)
    nx.draw_networkx_nodes(g, pos, ax=ax, node_color=[PAL[c.community[p] % 20] for p in g.nodes],
                           node_size=[60 + 22 * g.degree(p) for p in g.nodes], edgecolors='white', linewidths=.6)
    nx.draw_networkx_labels(g, pos, labels={p: tick[p] for p in g.nodes}, ax=ax, font_size=6)
    ax.set_title(f'{METHODS[k]} MST + Louvain ({c.community.nunique()} communities)'); ax.axis('off')
fig.legend(handles=[Line2D([], [], color='#222', lw=1.8, label=f'Edge in both MSTs ({len(common)})'),
                    Line2D([], [], color='#bbb', lw=1, label='Edge in one MST only')], loc='lower center', ncol=2, frameon=False)
fig.suptitle('2024 MST networks, same node positions (colours are NOT comparable across panels)', y=0.98)
fig.savefig(FIG / '01_mst_networks.png', dpi=160, bbox_inches='tight'); plt.close(fig)

# 2) community size distributions
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, k in zip(axes, METHODS):
    s = comm[k].community.value_counts().sort_index()
    ax.bar(s.index.astype(str), s.values, color='#287D8E')
    for i, v in enumerate(s.values): ax.text(i, v + .2, v, ha='center', fontsize=8)
    ax.set(title=f'{METHODS[k]}: {len(s)} communities, largest share {s.max()/100:.0%}',
           xlabel='Community (0 = largest)', ylabel='Stocks')
fig.savefig(FIG / '02_community_sizes.png', dpi=160, bbox_inches='tight'); plt.close(fig)

# 3) industry composition per community
divs = sorted(comm['pearson'].division.unique()); dcol = dict(zip(divs, plt.get_cmap('Set2').colors))
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
for ax, k in zip(axes, METHODS):
    t = pd.crosstab(comm[k].community, comm[k].division).reindex(columns=divs, fill_value=0)
    t.plot.bar(stacked=True, ax=ax, color=[dcol[d] for d in divs], legend=False, width=.8)
    ax.set(title=f'{METHODS[k]}: industry mix by community', xlabel='Community (0 = largest)', ylabel='Stocks')
    ax.tick_params(axis='x', rotation=0)
axes[1].legend(title='SIC division', fontsize=8, bbox_to_anchor=(1.01, 1), loc='upper left')
fig.savefig(FIG / '03_industry_composition.png', dpi=160, bbox_inches='tight'); plt.close(fig)

# 4) dependence measures and MST overlap
C = pd.read_csv(MAT / 'pearson_2024.csv', index_col=0).to_numpy(); M = pd.read_csv(MAT / 'mi_2024.csv', index_col=0).to_numpy()
iu = np.triu_indices(100, 1)
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
axes[0].scatter(C[iu], M[iu], s=5, alpha=.25, color='#287D8E')
axes[0].set(xlabel='Pearson correlation', ylabel='Mutual information (nats)', title='Pairwise dependence, 4,950 pairs')
axes[1].hist(C[iu], bins=40, color='#287D8E'); axes[1].set(xlabel='Pearson correlation', ylabel='Pairs', title='Pearson distribution')
only_p, only_m = len(G['pearson'].edges) - len(common), len(G['mi'].edges) - len(common)
axes[2].bar(['Both', 'Pearson only', 'MI only'], [len(common), only_p, only_m], color=['#222', '#287D8E', '#D69436'])
for i, v in enumerate([len(common), only_p, only_m]): axes[2].text(i, v + 1, v, ha='center')
axes[2].set(ylabel='MST edges', title=f'MST edge overlap (Jaccard {len(common)/(len(common)+only_p+only_m):.2f})')
fig.savefig(FIG / '04_dependence_and_edge_overlap.png', dpi=160, bbox_inches='tight'); plt.close(fig)
print('done', sorted(p.name for p in FIG.iterdir()))
