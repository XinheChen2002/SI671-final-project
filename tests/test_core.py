import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np, pandas as pd
from strategies import community_quota, select_community, select_random
from backtest import simulate_buy_and_hold
from volatility_decomposition import decompose

def comm(sizes): return pd.Series({i: c for i, c in enumerate(np.repeat(range(len(sizes)), sizes))})
rng = lambda s=1: np.random.default_rng(s)

def test_quota_cases():
    assert sorted(community_quota({0: 15, 1: 15, 2: 14, 3: 13, 4: 9, 5: 8, 6: 7, 7: 6, 8: 5, 9: 4, 10: 4}, 20, rng()).values()) == [1, 1] + [2] * 9
    assert set(community_quota({i: 5 for i in range(10)}, 20, rng()).values()) == {2}
    q = community_quota({i: 3 for i in range(25)}, 20, rng()); assert sum(q.values()) == 20 and set(q.values()) == {0, 1}   # Q>20
    assert community_quota({0: 50}, 20, rng()) == {0: 20}                                                                  # single community
    q = community_quota({0: 50, 1: 2, 2: 1}, 20, rng()); assert q[1] == 2 and q[2] == 1 and q[0] == 17                      # capacity shortfall
    q = community_quota({0: 10, 1: 10, 2: 10}, 20, rng()); assert sorted(q.values()) == [6, 7, 7]
def test_larger_get_remainder():
    q = community_quota({0: 20, 1: 5, 2: 4}, 20, rng()); assert q == {0: 11, 1: 5, 2: 4}
    q = community_quota({0: 30, 1: 20, 2: 5}, 20, rng()); assert q == {0: 8, 1: 7, 2: 5}
def test_tie_break_reproducible():
    c = comm([10, 10, 10]); assert select_community(c, rng(5)) == select_community(c, rng(5))
    assert select_community(c, rng(5)) != select_community(c, rng(6))
def test_selection_valid():
    c = comm([15, 15, 14, 13, 9, 8, 7, 6, 5, 4, 4])
    for s in range(50):
        sel = select_community(c, rng(s)); assert len(sel) == 20 == len(set(sel)) and set(sel) <= set(c.index)
        sel = select_random(c.index, rng(s)); assert len(sel) == 20 == len(set(sel))
def test_small_pool_errors():
    for f in (lambda: select_random(range(19), rng()), lambda: select_community(comm([10, 9]), rng())):
        try: f()
        except ValueError: continue
        raise AssertionError('should raise')
def test_buy_and_hold_hand_calc():
    d = pd.date_range('2025-01-06', periods=3, freq='B')
    r = pd.DataFrame({1: [.10, .20, 0.], 2: [0., 0., .10]}, index=d)
    cash = pd.DataFrame({1: [False, False, True], 2: [False] * 3}, index=d)
    out = simulate_buy_and_hold(r, cash, {1: d[1]}, [1, 2])
    np.testing.assert_allclose(out.nav, [1.05, 1.16, 1.21]); assert np.isclose(out.cash_weight.iloc[1], .66 / 1.16)
def test_volatility_decomposition_identity():
    g = pd.DataFrame({'sv_2025': [.40, .45, .50], 'annualized_volatility': [.20, .24, .26]}, index=['a', 'b', 'random'])
    g['ratio'] = g.annualized_volatility / g.sv_2025
    d = decompose(g)
    np.testing.assert_allclose(d.sum_pts, d.gap_vs_random_pts); np.testing.assert_allclose(d.gap_vs_random_pts, [-6, -2])
    # same stock volatility as random -> whole gap is in the ratio component
    g.loc['a', 'sv_2025'] = .50; g['ratio'] = g.annualized_volatility / g.sv_2025
    assert abs(decompose(g).loc['a', 'stock_volatility_component_pts']) < 1e-12
if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'): f(); print('PASS', k)
