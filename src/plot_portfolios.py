from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / 'outputs' / 'figures'; FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .2})
res = pd.read_csv(ROOT / 'outputs' / 'portfolios' / 'experiment_metrics_2025.csv')
order = ['random', 'pearson_community', 'mi_community']
name = {'random': 'Random', 'pearson_community': 'Pearson community', 'mi_community': 'MI community'}
col = {'random': '#8a8a8a', 'pearson_community': '#287D8E', 'mi_community': '#D69436'}
rng = np.random.default_rng(0)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
ax = axes[0]
for i, s in enumerate(order):
    v = res.loc[res.strategy == s, 'annualized_volatility'] * 100
    ax.boxplot(v, positions=[i], widths=.5, showfliers=False, medianprops={'color': 'k'})
    ax.scatter(i + rng.uniform(-.15, .15, len(v)), v, s=9, alpha=.45, color=col[s])
    ax.scatter([i], [v.mean()], marker='D', color='white', edgecolor='k', zorder=5, label='Mean' if i == 0 else None)
ax.set_xticks(range(3), [name[s] for s in order]); ax.set(ylabel='Annualized volatility (%)', title='2025 out-of-sample volatility, 100 portfolios per strategy'); ax.legend()
ax = axes[1]
bins = np.linspace(res.annualized_volatility.min(), res.annualized_volatility.max(), 25) * 100
for s in order: ax.hist(res.loc[res.strategy == s, 'annualized_volatility'] * 100, bins=bins, alpha=.5, color=col[s], label=name[s])
ax.set(xlabel='Annualized volatility (%)', ylabel='Portfolios', title='Volatility distributions'); ax.legend()
fig.savefig(FIG / '05_portfolio_volatility.png', dpi=160, bbox_inches='tight'); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
for s in order:
    d = res[res.strategy == s]
    axes[0].scatter(d.annualized_volatility * 100, d.cumulative_return * 100, s=14, alpha=.55, color=col[s], label=name[s])
    axes[1].scatter(d.formation_mean_pairwise_corr, d.annualized_volatility * 100, s=14, alpha=.55, color=col[s], label=name[s])
axes[0].set(xlabel='Annualized volatility (%)', ylabel='Cumulative 2025 return (%)', title='Risk vs return'); axes[0].legend()
axes[1].set(xlabel='Mean pairwise correlation of holdings (2024 formation)', ylabel='2025 annualized volatility (%)', title='Selected-stock correlation vs realised volatility')
fig.savefig(FIG / '06_risk_return_and_correlation.png', dpi=160, bbox_inches='tight'); plt.close(fig)
