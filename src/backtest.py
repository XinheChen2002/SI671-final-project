"""Buy-and-hold simulation with exit-to-cash rule (same logic as CRSP_2025_Processing_Exit_to_Cash.ipynb)."""
import numpy as np, pandas as pd

def simulate_buy_and_hold(returns, cash_mask, exit_at, selected, weights=None):
    chosen = list(selected)
    if not chosen or len(chosen) != len(set(chosen)): raise ValueError('empty or duplicate holdings')
    r = returns[chosen]
    assert r.notna().all().all() and np.isfinite(r.to_numpy()).all() and (r >= -1).all().all()
    w = pd.Series(1 / len(chosen), index=chosen) if weights is None else pd.Series(weights, dtype=float).reindex(chosen)
    assert np.isclose(w.sum(), 1) and (w >= 0).all()
    sleeves = (1 + r).cumprod().mul(w, axis=1)
    nav = sleeves.sum(axis=1)
    if not (nav > 0).all(): raise ValueError('portfolio wiped out')
    prev = nav.shift(1); prev.iloc[0] = 1.0
    ret = nav / prev - 1
    eod_cash = cash_mask[chosen].copy()
    for p in chosen:
        if p in exit_at: eod_cash.loc[exit_at[p], p] = True
    cash_w = sleeves.where(eod_cash, 0).sum(axis=1) / nav
    dd = nav / nav.cummax().clip(lower=1.0) - 1
    return pd.DataFrame({'nav': nav, 'daily_return': ret, 'cash_weight': cash_w, 'drawdown': dd})

def metrics(port, annualization=252):
    vol = port.daily_return.std(ddof=1) * np.sqrt(annualization)
    cum = port.nav.iloc[-1] - 1
    return {'annualized_volatility': vol, 'cumulative_return': cum,
            'return_to_volatility_rf0': cum / vol, 'max_drawdown': port.drawdown.min(),
            'year_end_cash_weight': port.cash_weight.iloc[-1]}
