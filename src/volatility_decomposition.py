"""Post-hoc, descriptive: split each strategy's 2025 portfolio-volatility gap vs random into a stock-volatility component and a
volatility-ratio component.

Definitions (per portfolio p):  vol_p = sv_p * ratio_p, where
  sv_p    = equal-weight mean of the 20 holdings' 2025 annualized volatility (same cash-adjusted daily returns as the backtest),
  ratio_p = vol_p / sv_p  (portfolio-to-stock volatility ratio).
The ratio is NOT a pure correlation measure: it also reflects dispersion of stock volatilities, buy-and-hold weight drift
and the cash position after the two exits (FL, LNW).

Comparison: strategy means, not pairs (portfolios of different strategies are not matched). For strategy X vs random R,
SV = mean of sv_p over the 100 portfolios, VOL = mean of vol_p, RATIO = VOL / SV (ratio of means, so VOL = SV * RATIO exactly;
this avoids the mean-of-products problem):
  gap = VOL_X - VOL_R = (SV_X - SV_R) * RATIO_R          [stock-volatility component, random ratio as reference]
                      + (RATIO_X - RATIO_R) * SV_X        [volatility-ratio component]
The interaction term is assigned to the ratio component. The assignment is order dependent, so the reverse order
(ratio at X for the stock component, stock volatility at R for the ratio component) is saved as *_alt columns.
Exploratory, chosen after seeing the main results; reads saved outputs only; no significance test.
"""
from pathlib import Path
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs' / 'portfolios'; FIG = ROOT / 'outputs' / 'figures'; FIG.mkdir(parents=True, exist_ok=True)
ORDER = ['pearson_community', 'mi_community', 'random']
NAME = {'pearson_community': 'Pearson', 'mi_community': 'MI', 'random': 'Random'}
COL = {'pearson_community': '#287D8E', 'mi_community': '#D69436', 'random': '#8a8a8a'}


def decompose(strategy_means, baseline='random'):
    """strategy_means: DataFrame indexed by strategy with columns sv_2025, ratio, annualized_volatility (fractions)."""
    r = strategy_means.loc[baseline]; rows = {}
    for s in strategy_means.index.drop(baseline):
        x = strategy_means.loc[s]
        stock = (x.sv_2025 - r.sv_2025) * r.ratio
        comove = (x.ratio - r.ratio) * x.sv_2025
        stock_alt = (x.sv_2025 - r.sv_2025) * x.ratio
        comove_alt = (x.ratio - r.ratio) * r.sv_2025
        rows[s] = {'gap_vs_random_pts': (x.annualized_volatility - r.annualized_volatility) * 100,
                   'stock_volatility_component_pts': stock * 100, 'ratio_component_pts': comove * 100,
                   'sum_pts': (stock + comove) * 100,
                   'stock_volatility_component_alt_pts': stock_alt * 100, 'ratio_component_alt_pts': comove_alt * 100}
    return pd.DataFrame(rows).T


def main():
    met = pd.read_csv(OUT / 'experiment_metrics_2025.csv')
    hold = pd.read_csv(OUT / 'portfolio_holdings.csv')
    rets = pd.read_csv(ROOT / 'crsp_2025_outputs' / 'holding_returns_2025.csv', index_col='date', parse_dates=True)
    rets.columns = rets.columns.astype(int)
    sv25 = rets.std(ddof=1) * np.sqrt(252)                    # same cash-adjusted returns and annualization as the backtest
    hold['sv_2025'] = hold.PERMNO.map(sv25)
    per = hold.groupby('experiment').sv_2025.mean()
    d = met[['experiment', 'strategy', 'trial', 'annualized_volatility', 'formation_mean_stock_vol']].rename(
        columns={'formation_mean_stock_vol': 'sv_2024'})
    d['sv_2025'] = d.experiment.map(per)
    assert d.sv_2025.notna().all() and len(d) == 300
    d['ratio'] = d.annualized_volatility / d.sv_2025
    d.to_csv(OUT / 'volatility_decomposition_2025.csv', index=False)

    g = d.groupby('strategy')[['sv_2024', 'sv_2025', 'ratio', 'annualized_volatility']].mean().loc[ORDER]
    g['ratio'] = g.annualized_volatility / g.sv_2025          # strategy-level ratio (ratio of means) keeps the identity exact
    dec = decompose(g)
    assert np.allclose(dec.gap_vs_random_pts, dec.sum_pts, atol=1e-6)
    assert np.allclose(dec.gap_vs_random_pts, dec.stock_volatility_component_alt_pts + dec.ratio_component_alt_pts, atol=1e-6)
    summ = g.join(dec, how='left'); summ.to_csv(OUT / 'volatility_decomposition_summary.csv')
    (OUT / 'volatility_decomposition_params.json').write_text(json.dumps({
        'baseline': 'random', 'n_portfolios': 300, 'annualization': 252,
        'returns': 'crsp_2025_outputs/holding_returns_2025.csv (cash-adjusted: 0% after exit)',
        'comparison': 'strategy means vs random (not paired); ratio = mean vol / mean stock vol; interaction assigned to the ratio component; reverse order saved as *_alt',
        'note': 'descriptive, post-hoc; one evaluation year; the ratio is not a pure correlation measure (also reflects stock-vol dispersion, weight drift, post-exit cash); no significance test'}, indent=2))
    print((g * 100).round(2).to_string()); print(dec.round(3).to_string())

    plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .2})
    fig, ax = plt.subplots(1, 4, figsize=(15, 4.8), gridspec_kw={'width_ratios': [1, 1, 1, 1.15]})
    for a, col, title, yl, k in [(ax[0], 'sv_2024', '(a) Holdings’ mean stock\nvolatility, 2024 (formation)', '%, annualized', 100),
                                 (ax[1], 'sv_2025', '(b) Holdings’ mean stock\nvolatility, 2025 (realized)', '%, annualized', 100),
                                 (ax[2], 'ratio', '(c) Portfolio-to-stock volatility\nratio, 2025', '%', 100)]:
        vals = [d.loc[d.strategy == s, col] * k for s in ORDER]
        b = a.boxplot(vals, tick_labels=[NAME[s] for s in ORDER], patch_artist=True, widths=.55, showfliers=False,
                      medianprops={'color': '#14213D', 'lw': 2})
        for p, s in zip(b['boxes'], ORDER): p.set(facecolor=COL[s], alpha=.85, edgecolor=COL[s])
        for i, v in enumerate(vals): a.plot(i + 1, v.mean(), 'D', color='white', mec='#14213D', ms=7)
        a.set_title(title, fontsize=13, loc='left', color='#14213D', fontweight='bold'); a.set_ylabel(yl)
    a = ax[3]
    for i, s in enumerate(['pearson_community', 'mi_community']):
        st, co = dec.loc[s, 'stock_volatility_component_pts'], dec.loc[s, 'ratio_component_pts']
        a.bar(i, st, .5, color='#14213D', label='Stock-volatility component' if i == 0 else None)
        a.bar(i, co, .5, bottom=st if st * co > 0 else 0, color='#7FB5C0', label='Volatility-ratio component' if i == 0 else None)
        a.text(i, min(st + min(co, 0), 0) - .12, f'{st + co:+.2f} pt', ha='center', va='top', fontsize=13, fontweight='bold', color='#14213D')
    a.axhline(0, color='#14213D', lw=1); a.set_xticks([0, 1], ['Pearson', 'MI']); a.set_ylim(-1.9, .35)
    a.set_title('(d) Descriptive decomposition of\nthe volatility gap vs random', fontsize=13, loc='left', color='#14213D', fontweight='bold')
    a.set_ylabel('percentage points'); a.legend(frameon=False, fontsize=11, loc='lower right', bbox_to_anchor=(1.0, .02))
    fig.tight_layout(); fig.savefig(FIG / '08_stock_volatility_decomposition.png', dpi=160, bbox_inches='tight'); plt.close(fig)


if __name__ == '__main__':
    main()
