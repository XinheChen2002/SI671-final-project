"""Build 2024 formation log-return matrix, Pearson and MI matrices for the fixed 100 stocks.
Only 2024 data is used. MI: 5 equal-frequency bins per stock (fewer if boundaries repeat),
empirical joint frequencies, natural log (nats)."""
import json, hashlib
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs' / 'matrices'; OUT.mkdir(parents=True, exist_ok=True)
START, END, N_BINS = '2024-01-01', '2024-12-31', 5

ids = pd.read_csv(ROOT / 'permno_list_2025.csv').PERMNO.tolist()
raw = pd.read_csv(ROOT / '2024.csv', keep_default_na=False, na_values=[''],
                  dtype={'HdrCUSIP':'string','Ticker':'string'})
raw = raw[raw.PERMNO.isin(ids)].drop_duplicates().copy()   # exact duplicate rows only; conflicts caught below
raw['DlyCalDt'] = pd.to_datetime(raw.DlyCalDt)
raw = raw[raw.DlyCalDt.between(START, END)]
assert not raw.duplicated(['PERMNO','DlyCalDt']).any()
assert raw.PERMNO.nunique() == 100

simple = raw.pivot(index='DlyCalDt', columns='PERMNO', values='DlyRet').reindex(columns=ids)
status = raw.pivot(index='DlyCalDt', columns='PERMNO', values='DlyRetMissFlg').reindex(columns=ids)
assert simple.shape == (252, 100), simple.shape
assert simple.notna().all().all() and status.eq('NA').all().all(), 'missing/invalid 2024 return'
assert simple.gt(-1).all().all()
logret = np.log1p(simple)
assert np.isfinite(logret.to_numpy()).all()
tick = raw.sort_values('DlyCalDt').groupby('PERMNO').Ticker.last().reindex(ids)

# Pearson
pear = logret.corr(method='pearson')
assert np.allclose(pear, pear.T) and pear.min().min() >= -1 - 1e-12 and np.allclose(np.diag(pear), 1)
assert (logret.std() > 0).all()

# MI
def bin_labels(x):
    for k in range(N_BINS, 1, -1):
        try:
            b, edges = pd.qcut(x, k, labels=False, retbins=True, duplicates='drop')
            if b.nunique() == k: return b.to_numpy(), edges
        except ValueError: pass
    return np.zeros(len(x), int), np.array([x.min(), x.max()])
labels, bininfo = {}, []
for p in ids:
    b, e = bin_labels(logret[p]); labels[p] = b
    bininfo.append({'PERMNO': p, 'Ticker': tick[p], 'n_bins': int(len(np.unique(b))),
                    'bin_sizes': json.dumps(np.bincount(b).tolist()), 'edges': json.dumps([float(v) for v in e])})
def mutual_info(a, b):
    ka, kb = a.max() + 1, b.max() + 1
    joint = np.zeros((ka, kb)); np.add.at(joint, (a, b), 1); joint /= joint.sum()
    pa, pb = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    nz = joint > 0
    return float((joint[nz] * np.log(joint[nz] / (pa @ pb)[nz])).sum())
mi = pd.DataFrame(0.0, index=ids, columns=ids)
for i, p in enumerate(ids):
    for q in ids[i:]:
        mi.loc[p, q] = mi.loc[q, p] = mutual_info(labels[p], labels[q])
assert np.allclose(mi, mi.T) and mi.min().min() >= -1e-12

logret.to_csv(OUT / 'formation_log_returns_2024.csv', index_label='date')
simple.to_csv(OUT / 'formation_simple_returns_2024.csv', index_label='date')
pear.to_csv(OUT / 'pearson_2024.csv', index_label='PERMNO')
mi.to_csv(OUT / 'mi_2024.csv', index_label='PERMNO')
pd.DataFrame(bininfo).to_csv(OUT / 'mi_bins_2024.csv', index=False)
meta = {'formation': [START, END], 'n_days': 252, 'n_stocks': 100, 'return': 'ln(1+DlyRet), total return',
        'mi_bins': N_BINS, 'mi_estimator': 'equal-frequency discretisation, empirical joint, natural log (nats)',
        'mi_diagonal': 'entropy of binned series (not set to 1)',
        'source_sha256': hashlib.sha256(open(ROOT/'2024.csv','rb').read()).hexdigest(),
        'order': 'permno_list_2025.csv'}
(OUT / 'matrices_meta.json').write_text(json.dumps(meta, indent=2))
off = ~np.eye(100, dtype=bool)
print('bins used:', pd.DataFrame(bininfo).n_bins.value_counts().to_dict())
print('Pearson offdiag mean/min/max', pear.to_numpy()[off].mean(), pear.to_numpy()[off].min(), pear.to_numpy()[off].max())
print('MI offdiag mean/min/max', mi.to_numpy()[off].mean(), mi.to_numpy()[off].min(), mi.to_numpy()[off].max(), 'diag', mi.to_numpy().diagonal()[:3])
from scipy.stats import spearmanr
print('Spearman(|Pearson|, MI) offdiag:', spearmanr(np.abs(pear.to_numpy()[off]), mi.to_numpy()[off])[0])
