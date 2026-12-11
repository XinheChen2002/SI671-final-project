from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; S = ROOT / 'outputs' / 'stability'; FIG = ROOT / 'outputs' / 'figures'
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .2})
r = pd.read_csv(S / 'ari_summary.csv').set_index('comparison')
fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), gridspec_kw={'width_ratios': [1.1, 1, 1]})
ax = axes[0]
labels = ['Pearson', 'MI']; x = np.arange(2); w = .25
v = {'Cross-year (2024 vs 2025)': [r.loc['pearson: 2024 vs 2025 (main)', 'ARI'], r.loc['mi: 2024 vs 2025 (main)', 'ARI']],
     'Within-year agreement across Louvain seeds': [np.mean([r.loc[f'pearson {y}: Louvain seed noise (mean pairwise, 20 seeds)', 'ARI'] for y in (2024, 2025)]),
                                        np.mean([r.loc[f'mi {y}: Louvain seed noise (mean pairwise, 20 seeds)', 'ARI'] for y in (2024, 2025)])],
     'Random-label null (95th pct)': [0.026, 0.026]}
for i, (k, c) in enumerate(zip(v, ['#287D8E', '#bbb', '#D69436'])):
    b = ax.bar(x + (i - 1) * w, v[k], w, label=k, color=c)
    for rect, val in zip(b, v[k]): ax.text(rect.get_x() + w / 2, val + .015, f'{val:.2f}', ha='center', fontsize=8)
ax.set_xticks(x, labels); ax.set(ylabel='Adjusted Rand Index', ylim=(0, 1.4), title='Community stability on 98 common stocks'); ax.legend(fontsize=8, loc='upper center')
for ax, k, t in zip(axes[1:], ['pearson', 'mi'], ['Pearson', 'MI']):
    c = pd.read_csv(S / f'contingency_{k}.csv', index_col=0)
    im = ax.imshow(c.to_numpy(), cmap='Blues', aspect='auto'); ax.grid(False)
    ax.set_xticks(range(c.shape[1]), c.columns); ax.set_yticks(range(c.shape[0]), c.index)
    for i in range(c.shape[0]):
        for j in range(c.shape[1]):
            if c.iat[i, j]: ax.text(j, i, c.iat[i, j], ha='center', va='center', fontsize=8, color='white' if c.iat[i, j] > c.to_numpy().max() / 2 else 'k')
    ax.set(xlabel='2025 community', ylabel='2024 community', title=f'{t}: 2024 vs 2025 membership')
fig.savefig(FIG / '07_temporal_stability.png', dpi=160, bbox_inches='tight')
