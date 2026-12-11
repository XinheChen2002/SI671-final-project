"""3 strategies x 100 trials, 2024 communities -> 2025 buy-and-hold evaluation (exit-to-cash rule)."""
import json, sys
from pathlib import Path as _P; sys.path.insert(0, str(_P(__file__).resolve().parent))
from pathlib import Path
import numpy as np, pandas as pd
from strategies import select_community, select_random, P
from backtest import simulate_buy_and_hold, metrics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs' / 'portfolios'; OUT.mkdir(parents=True, exist_ok=True)
N_TRIALS, BASE_SEED = 100, 671
STRATS = {'pearson_community': 0, 'mi_community': 1, 'random': 2}

ids = pd.read_csv(ROOT / 'permno_list_2025.csv').PERMNO.tolist()
comm = {k: pd.read_csv(ROOT / 'outputs' / 'networks' / f'communities_{k}_2024.csv').set_index('PERMNO').community
        for k in ('pearson', 'mi')}
ev = ROOT / 'crsp_2025_outputs'
rets = pd.read_csv(ev / 'holding_returns_2025.csv', index_col='date', parse_dates=True); rets.columns = rets.columns.astype(int)
mask = pd.read_csv(ev / 'post_exit_cash_mask_2025.csv', index_col='date', parse_dates=True).astype(bool); mask.columns = mask.columns.astype(int)
exit_at = {int(r.PERMNO): pd.Timestamp(r.exit_date) for r in pd.read_csv(ev / 'exit_events_2025.csv').itertuples()}
# formation-period (2024) statistics for the selected stocks: determined before looking at 2025
flog = pd.read_csv(ROOT / 'outputs' / 'matrices' / 'formation_log_returns_2024.csv', index_col='date'); flog.columns = flog.columns.astype(int)
f_vol = flog.std(ddof=1) * np.sqrt(252); f_corr = flog.corr()
tick = pd.read_csv(ROOT / 'stock_universe.csv').set_index('PERMNO').Ticker

rows, holdings, navs, seeds = [], [], {}, []
for strat, sid in STRATS.items():
    for t in range(N_TRIALS):
        seed_seq = np.random.SeedSequence([BASE_SEED, sid, t]); rng = np.random.default_rng(seed_seq)
        sel = select_random(ids, rng) if strat == 'random' else select_community(comm[strat.split('_')[0]], rng)
        assert len(sel) == P == len(set(sel)) and set(sel) <= set(ids)
        port = simulate_buy_and_hold(rets, mask, exit_at, sel)
        c = f_corr.loc[sel, sel].to_numpy()
        m = metrics(port) | {'formation_mean_stock_vol': float(f_vol[sel].mean()),
                             'formation_mean_pairwise_corr': float(c[np.triu_indices(P, 1)].mean())}
        rows.append({'strategy': strat, 'trial': t, 'experiment': f'{strat}_{t:03d}', **m})
        holdings += [{'experiment': f'{strat}_{t:03d}', 'strategy': strat, 'trial': t, 'PERMNO': p, 'Ticker': tick[p], 'initial_weight': 1 / P} for p in sel]
        navs[f'{strat}_{t:03d}'] = port.nav
        seeds.append({'experiment': f'{strat}_{t:03d}', 'seed_sequence_entropy': [BASE_SEED, sid, t]})
res = pd.DataFrame(rows)
assert len(res) == 300 and res.groupby('strategy').size().eq(100).all()
res.to_csv(OUT / 'experiment_metrics_2025.csv', index=False)
pd.DataFrame(holdings).to_csv(OUT / 'portfolio_holdings.csv', index=False)
pd.DataFrame(navs).to_csv(OUT / 'portfolio_nav_2025.csv', index_label='date')
pd.DataFrame(seeds).to_csv(OUT / 'experiment_seeds.csv', index=False)
q = lambda x: pd.Series({'mean': x.mean(), 'std': x.std(), 'min': x.min(), 'p10': x.quantile(.1), 'p25': x.quantile(.25),
                         'median': x.median(), 'p75': x.quantile(.75), 'p90': x.quantile(.9), 'max': x.max()})
summ = pd.concat({m: res.groupby('strategy')[m].apply(q).unstack() for m in
                  ['annualized_volatility', 'cumulative_return', 'return_to_volatility_rf0', 'max_drawdown',
                   'formation_mean_stock_vol', 'formation_mean_pairwise_corr']})
summ.to_csv(OUT / 'strategy_summary_2025.csv')
json.dump({'n_trials': N_TRIALS, 'base_seed': BASE_SEED, 'seed_rule': 'SeedSequence([671, strategy_id, trial])',
           'strategy_ids': STRATS, 'portfolio_size': P, 'weights': 'initial equal, buy-and-hold, no rebalancing',
           'exit_rule': 'exit event day return counted once; wealth then cash at 0% return',
           'annualization_days': 252, 'return_to_volatility': 'cumulative return / annualized volatility, risk-free rate = 0'},
          open(OUT / 'experiment_params.json', 'w'), indent=2)
pd.set_option('display.width', 200); pd.set_option('display.float_format', '{:.4f}'.format)
print(summ.loc[['annualized_volatility', 'cumulative_return', 'formation_mean_pairwise_corr']].round(4).to_string())
