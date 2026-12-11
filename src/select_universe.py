"""Stratified selection of ~100 stocks from the 2024 candidate universe.
Uses only 2024 (formation-period) information. Seed fixed below."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'crsp_preprocessing_outputs'
SEED, N_TARGET = 671, 100
MIN_CAP_KUSD = 1_000_000        # median 2024 market cap >= USD 1B
MIN_DOLLAR_VOL = 5_000_000      # median daily dollar-volume proxy >= USD 5M
MIN_PER_STRATUM = 3

def division(sic):
    s = sic // 100
    if s < 15: return 'Agri_Mining'
    if s < 18: return 'Construction'
    if s < 40: return 'Manufacturing'
    if s < 50: return 'Transport_Utilities'
    if s < 52: return 'Wholesale'
    if s < 60: return 'Retail'
    if s < 68: return 'Finance_RealEstate'
    return 'Services'

c = pd.read_csv(OUT / 'candidate_universe.csv')
c['division'] = c.SICCD.map(division)
c['elig_cap'] = c.median_cap_thousand_usd >= MIN_CAP_KUSD
c['elig_liq'] = (c.median_dollar_volume >= MIN_DOLLAR_VOL) & c.zero_volume_days.eq(0)
pool = c[c.elig_cap & c.elig_liq].copy()

# proportional allocation, largest remainder, floor of MIN_PER_STRATUM (capped by stratum size)
sizes = pool.division.value_counts()
quota = (sizes / sizes.sum() * N_TARGET)
alloc = np.maximum(np.floor(quota).astype(int), np.minimum(MIN_PER_STRATUM, sizes))
while alloc.sum() > N_TARGET:                    # trim the most over-allocated stratum
    alloc[(alloc - quota).idxmax()] -= 1
rem = (quota - alloc).sort_values(ascending=False)
for k in rem.index:
    if alloc.sum() >= N_TARGET: break
    if alloc[k] < sizes[k]: alloc[k] += 1

rng = np.random.default_rng(SEED)
chosen = []
for div, n in alloc.items():
    ids = np.sort(pool.loc[pool.division == div, 'PERMNO'].to_numpy())
    chosen += list(rng.choice(ids, size=n, replace=False))
c['selected'] = c.PERMNO.isin(chosen)
def reason(r):
    if r.selected: return f'selected: stratified sample ({r.division})'
    if not r.elig_cap: return 'excluded: median cap < $1B'
    if not r.elig_liq: return 'excluded: liquidity (dollar volume < $5M or zero-volume days)'
    return 'eligible but not drawn'
c['reason'] = c.apply(reason, axis=1)
uni = c[c.selected].sort_values(['division', 'PERMNO'])
cols = ['PERMNO','PERMCO','Ticker','IssuerNm','SICCD','sic2','division','median_cap_thousand_usd','median_dollar_volume']
uni[cols].to_csv(ROOT / 'stock_universe.csv', index=False)
c[['PERMNO','Ticker','IssuerNm','division','selected','reason']].to_csv(OUT / 'universe_selection_log.csv', index=False)
uni[['PERMNO']].to_csv(ROOT / 'permno_list_2025.csv', index=False)
json.dump({'seed':SEED,'n_target':N_TARGET,'min_cap_kusd':MIN_CAP_KUSD,'min_dollar_volume':MIN_DOLLAR_VOL,
           'min_per_stratum':MIN_PER_STRATUM,'pool_size':len(pool),'pool_by_division':sizes.to_dict(),
           'allocation':{k:int(v) for k,v in alloc.items()},'selected':len(uni)},
          open(OUT / 'universe_selection_params.json','w'), indent=2)
print(len(pool), len(uni)); print(pd.DataFrame({'pool':sizes,'alloc':alloc}))
