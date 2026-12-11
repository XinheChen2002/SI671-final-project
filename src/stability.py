"""Retrospective cross-year community stability (route A): 2024 vs 2025, ARI on the common stock set.
2025 networks use OBSERVED returns only (no cash padding); 2025 communities are never used for portfolio selection."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, networkx as nx
from sklearn.metrics import adjusted_rand_score as ari
from netlib import pipeline, louvain, distances, mi_matrix

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs' / 'stability'; OUT.mkdir(parents=True, exist_ok=True)
ids = pd.read_csv(ROOT / 'permno_list_2025.csv').PERMNO.tolist()
f24 = pd.read_csv(ROOT / 'outputs/matrices/formation_log_returns_2024.csv', index_col='date'); f24.columns = f24.columns.astype(int)
obs = pd.read_csv(ROOT / 'crsp_2025_outputs/observed_returns_2025.csv', index_col='date'); obs.columns = obs.columns.astype(int)
assert (obs > -1).where(obs.notna(), True).all().all()
full = obs.columns[obs.notna().all()]; excluded = sorted(set(obs.columns) - set(full))
f25 = np.log1p(obs[full]); common = sorted(full)
tick = pd.read_csv(ROOT / 'stock_universe.csv').set_index('PERMNO').Ticker
print('2025 dates:', len(f25), '| common stocks:', len(common), '| excluded (exit in 2025):', {p: tick[p] for p in excluded})

c24 = {k: pd.read_csv(ROOT / f'outputs/networks/communities_{k}_2024.csv').set_index('PERMNO').community for k in ('pearson', 'mi')}
n25 = pipeline(f25)                                          # 2025 on the 98 common stocks
n24c = pipeline(f24[common])                                 # sensitivity: 2024 rebuilt on the same 98
# sanity: 2024 pipeline reproduces the saved 100-stock communities
chk = pipeline(f24)
for k in c24: assert (chk[k][0].reindex(c24[k].index).to_numpy() == c24[k].to_numpy()).all(), f'{k} 2024 mismatch'

rows = []
def add(name, a, b, note):
    idx = sorted(set(a.index) & set(b.index)); rows.append({'comparison': name, 'n_common': len(idx), 'ARI': ari(a[idx], b[idx]), 'note': note})
for k in ('pearson', 'mi'):
    add(f'{k}: 2024 vs 2025 (main)', c24[k], n25[k][0], '2024 partition from 100 stocks, restricted to common set')
    add(f'{k}: 2024 vs 2025 (rebuilt on common set)', n24c[k][0], n25[k][0], 'both years rebuilt on the same stocks')
add('pearson vs MI, 2024', c24['pearson'], c24['mi'], 'same year, between methods')
add('pearson vs MI, 2025', n25['pearson'][0], n25['mi'][0], 'same year, between methods')
# Louvain seed noise ceiling: ARI between seeds within the same network
def noise(G, n=20):
    base = {s: pd.Series({p: i for i, c in enumerate(nx.community.louvain_communities(G, weight='similarity', seed=s)) for p in c}).sort_index() for s in range(n)}
    v = [ari(base[a], base[b]) for a in range(n) for b in range(a + 1, n)]; return np.mean(v), np.min(v)
nz = {}
for k in ('pearson', 'mi'):
    for yr, net in (('2024', n24c[k]), ('2025', n25[k])):
        nz[f'{k}_{yr}'] = noise(net[1]); rows.append({'comparison': f'{k} {yr}: Louvain seed noise (mean pairwise, 20 seeds)', 'n_common': len(common), 'ARI': nz[f'{k}_{yr}'][0], 'note': f'min {nz[f"{k}_{yr}"][1]:.3f}'})
# permutation baseline: ARI of 2024 partition vs shuffled 2025 labels
rng = np.random.default_rng(671)
for k in ('pearson', 'mi'):
    a = c24[k][common].to_numpy(); b = n25[k][0][common].to_numpy()
    perm = [ari(a, rng.permutation(b)) for _ in range(2000)]
    obs_ari = ari(a, b)
    rows.append({'comparison': f'{k}: permutation null (2000 shuffles)', 'n_common': len(common), 'ARI': float(np.mean(perm)),
                 'note': f'95th pct {np.percentile(perm, 95):.3f}; observed {obs_ari:.3f}; share >= observed {np.mean(np.array(perm) >= obs_ari):.4f}'})
res = pd.DataFrame(rows); res.to_csv(OUT / 'ari_summary.csv', index=False)
for k in ('pearson', 'mi'):
    pd.DataFrame({'PERMNO': common, 'Ticker': [tick[p] for p in common], 'community_2024': c24[k][common].to_numpy(),
                  'community_2025': n25[k][0][common].to_numpy()}).to_csv(OUT / f'communities_2024_vs_2025_{k}.csv', index=False)
    pd.crosstab(c24[k][common].rename('2024'), n25[k][0][common].rename('2025')).to_csv(OUT / f'contingency_{k}.csv')
    s = n25[k][0].value_counts().sort_values(ascending=False); print(k, '2025 community sizes', s.tolist())
json.dump({'n_common': len(common), 'excluded': {int(p): tick[p] for p in excluded}, 'dates_2025': len(f25),
           'returns': 'observed 2025 total returns, ln(1+r), no cash padding', 'seed': 671, 'resolution': 1.0},
          open(OUT / 'stability_params.json', 'w'), indent=2)
pd.set_option('display.width', 220, 'display.max_colwidth', 90); print(res.round(3).to_string())
