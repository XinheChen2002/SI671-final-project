# Network-Based Stock Diversification: Pearson Correlation vs Mutual Information

SI 671 course project. We build stock networks from two dependence measures (Pearson correlation and mutual information), extract a minimum spanning tree (MST), detect communities with Louvain, and compare (1) the network structures, (2) the out-of-sample risk of portfolios picked from communities versus random picks, and (3) the year-to-year stability of the communities.

| | |
|---|---|
| Universe | 100 US common stocks, stratified by SIC division from a 2024 candidate pool |
| Data | CRSP Stock Version 2 (CIZ) Daily Stock File via WRDS, daily frequency |
| Formation period | 2024-01-02 to 2024-12-31 (252 trading days) |
| Evaluation period | 2025-01-02 to 2025-12-31 (250 trading days) |
| Strategies | Pearson-community, MI-community, random; 20 stocks, equal weight, 100 trials each (300 portfolios) |
| Random seed | 671 everywhere (see "Randomness") |

## 1. Data access

The raw data are **not** distributed with this repository (WRDS licence). To reproduce you need a WRDS account with CRSP access.

1. In WRDS, open CRSP, Stock - Version 2 (CIZ), Daily Stock File. Download all securities for 2024-01-01 to 2024-12-31 and save it as `2024.csv` in the project root.
2. After running step 2 below, you get `permno_list_2025.csv` (100 PERMNOs). Download the same Daily Stock File for those PERMNOs from 2024-12-01 to 2025-12-31, keeping delisted securities, and save it as `2025.csv` in the project root. The 2024-12 rows are only a buffer; the evaluation uses 2025 dates only.

Columns expected in both files:
`PERMNO, HdrCUSIP, PrimaryExch, ConditionalType, TradingStatusFlg, USIncFlg, IssuerType, SecurityType, SecuritySubType, ShareType, Ticker, PERMCO, SICCD, IssuerNm, DlyCalDt, DlyDelFlg, DlyPrc, DlyPrcFlg, DlyCap, DlyRet, DlyRetx, DlyRetMissFlg, DlyVol, DlyCumFacPr`

Notes: CIZ already folds the delisting return into `DlyRet` of the event record, so we use it once and never add it again. The "NA" string in categorical columns is a CRSP code, not a missing value; the loaders keep it.

## 2. Environment

Python 3.13 (3.10+ should work). Install the versions we used:

```bash
pip install -r requirements.txt
pip install jupyter nbconvert   # only needed to run the two notebooks
```

`requirements.txt`: pandas 2.2.3, numpy 2.1.3, scipy 1.15.3, scikit-learn 1.6.1, networkx 3.4.2, matplotlib 3.10.0, streamlit 1.45.1, plotly 5.24.1. About 4 GB of free memory is recommended for the 2024 notebook (2.4 million rows).

## 3. Run order

Run everything from the project root. Each step reads files produced by the previous steps.

| Step | Command | Produces |
|---|---|---|
| 1 | `jupyter nbconvert --to notebook --execute --inplace CRSP_2024_Preprocessing.ipynb` | `crsp_preprocessing_outputs/` (quality table, 3,619-stock candidate pool, figures) |
| 2 | `python src/select_universe.py` | `stock_universe.csv`, `permno_list_2025.csv`, selection log |
| 3 | download `2025.csv` (section 1) | |
| 4 | `jupyter nbconvert --to notebook --execute --inplace CRSP_2025_Processing_Exit_to_Cash.ipynb` | `crsp_2025_outputs/` (evaluation returns, exit events, cash mask) |
| 5 | `python src/build_matrices.py` | `outputs/matrices/` (log returns, Pearson, MI, bins) |
| 6 | `python src/build_networks.py` | `outputs/networks/` (distances, MST edges, communities, parameters) |
| 7 | `python src/plot_networks.py` | `outputs/figures/01-04` |
| 8 | `python src/run_experiments.py` | `outputs/portfolios/` (300 experiments) |
| 9 | `python src/plot_portfolios.py` | `outputs/figures/05-06` |
| 10 | `python src/stability.py` then `python src/plot_stability.py` | `outputs/stability/`, `outputs/figures/07` |
| 10b | `python src/volatility_decomposition.py` (post-hoc, optional) | `outputs/portfolios/volatility_decomposition_*.csv`, `outputs/figures/08` |
| 11 | `streamlit run app/app.py` | dashboard on http://localhost:8501 |
| test | `python tests/test_core.py` | 7 unit tests (quota rules, selection validity, buy-and-hold hand calculation) |

The dashboard only reads saved files from `outputs/`; it does not recompute experiments. The "Portfolio comparison" tab includes the post-hoc volatility decomposition, which needs step 10b to have been run.

## 4. Method summary

Detailed choices are stored in `outputs/*/..._params.json` files; the main points:

- **Returns.** Daily CRSP total return `DlyRet`. Networks use `ln(1 + DlyRet)`; backtests use simple returns.
- **Universe.** Candidates are year-end-2024 US common stocks (EQTY/COM, ShareType NS, US-incorporated, exchanges N/A/Q, active) with full 2024 return coverage, one security per PERMCO (3,619). The 100-stock sample then requires median 2024 market cap of at least 1 billion USD, median dollar-volume proxy of at least 5 million USD, and no zero-volume day. It is drawn proportionally by SIC division (minimum 3 per stratum) with seed 671. Only 2024 information is used.
- **Pearson.** Standard correlation of 2024 log returns. Distance `sqrt(2(1 - rho))` (Mantegna; Eq. 9 in the reference paper).
- **Mutual information.** Each stock's returns are cut into 5 equal-frequency bins (fewer if boundaries repeat; never needed here). MI is computed from empirical joint bin frequencies with the natural log. The diagonal is the binned entropy, not 1. Distance `max(M) - M`, where the maximum is taken over the whole matrix (Eq. 10 of the paper; the paper does not state its MI estimator, so the binning is our choice).
- **MST.** Kruskal with deterministic tie-breaking by (distance, PERMNO pair); checked to be a tree with N-1 edges and to match the networkx MST weight.
- **Louvain.** Edge weight `1 / distance` (the paper says weights are "inverted"; the exact form is our choice), resolution 1.0, seed 671, networkx implementation. Community 0 is the largest; labels are not comparable across methods.
- **Selection (20 stocks).** Equal quota per community, remainder to the largest communities; with more than 20 communities, one stock from each of the 20 largest. Unused quota (small communities) is reassigned one slot at a time to the community with the most spare capacity. Stocks are drawn at random without replacement inside communities. The random baseline draws 20 of the 100 stocks. Selection never reads evaluation-period returns.
- **Backtest.** Initial equal weights (1/20), buy-and-hold in 2025, no rebalancing. Two stocks (FL, LNW) leave the CRSP universe in 2025: their reported event-day return is counted once, then the position is held as cash at 0% return and is never reallocated. This is a simplified valuation convention, not a reconstruction of deal settlement.
- **Metrics.** Annualized volatility (daily portfolio simple-return std x sqrt(252)) is the primary metric. Also cumulative return, maximum drawdown, return/volatility (cumulative 2025 return divided by annualized volatility, computed per portfolio and then averaged; not a Sharpe ratio), and the holdings' mean 2024 volatility and pairwise correlation.
- **Stability.** Route A (2024 vs 2025). 2025 networks use observed returns only (no cash padding), so the 98 stocks with a full 2025 history are compared with the Adjusted Rand Index. Reported with a Louvain seed-noise baseline and a label-permutation null. It is retrospective: 2025 communities are never used to build portfolios.

## 5. Output files

| Path | Meaning |
|---|---|
| `stock_universe.csv` | the 100 selected stocks with industry, size and liquidity |
| `permno_list_2025.csv` | PERMNOs used for the 2025 download |
| `crsp_preprocessing_outputs/` | 2024 quality table, candidate pool, anomaly list, screening counts, selection log, figures |
| `crsp_2025_outputs/` | 2025 evaluation panel, observed and cash-adjusted returns, exit events, coverage, extreme-return flags, run manifest |
| `outputs/matrices/` | 2024 log returns, `pearson_2024.csv`, `mi_2024.csv`, MI bin edges, metadata |
| `outputs/networks/` | distance matrices, `mst_edges_*`, `communities_*`, `network_params_2024.json` |
| `outputs/portfolios/` | `experiment_metrics_2025.csv` (300 rows), `portfolio_holdings.csv`, `portfolio_nav_2025.csv`, seeds, `strategy_summary_2025.csv`, post-hoc, descriptive `volatility_decomposition_2025.csv` (per portfolio), `volatility_decomposition_summary.csv` (strategy means, components and reverse-order check), `volatility_decomposition_params.json` |
| `outputs/stability/` | `ari_summary.csv`, membership tables, contingency tables |
| `outputs/figures/` | seven report figures (networks, community sizes, industry mix, dependence and overlap, volatility, risk-return, stability) plus post-hoc figure 08 (stock volatility and portfolio-to-stock volatility ratio) |
| `src/` | pipeline code (`netlib.py` is the shared network library) |
| `app/app.py` | Streamlit dashboard |

## 6. Randomness

Everything uses seed 671. Louvain: `seed=671`. Universe sampling: `numpy.random.default_rng(671)`. Experiments: `SeedSequence([671, strategy_id, trial])` with strategy ids pearson_community=0, mi_community=1, random=2; the per-experiment seeds are listed in `outputs/portfolios/experiment_seeds.csv`. Louvain results depend on the seed (cross-seed ARI is about 0.9), so the same networkx version and seed are needed to get identical partitions.

## 7. Known limitations

- One evaluation year. The 100 trials per strategy reflect stock-selection randomness within 2025, not independent market years, so the differences are not statistically significant evidence.
- The universe is a liquid, mid/large-cap sample (about 1 billion USD market cap or more) and requires full 2024 coverage; it is biased toward older, continuously traded firms. The pool excludes ETFs, funds, ADRs and REITs.
- MI uses coarse 5-bin estimation; the paper does not specify its estimator.
- The Louvain weight transform is our choice. MST sparsification discards most pairwise information.
- Exit-to-cash is a simplified valuation rule; zero cash yield; no transaction costs.
- The trading calendar comes from the data files, not an independent exchange calendar.
- Extreme returns (for example FL +85.7% on 2025-05-15) are flagged but kept.
- Rolling-window stability (route B) was not run because only two years of data were obtained. The co-occurrence networks from the proposal were not built.

## 8. References

- Kitanovski et al. (2025). Network-based diversification of stock and cryptocurrency portfolios. *Applied Network Science* 10. https://doi.org/10.1007/s41109-025-00708-9
- Mantegna (1999). Hierarchical structure in financial markets. *European Physical Journal B* 11.
- WRDS documentation for CRSP Stock Version 2 (CIZ).

*AI-use disclosure, individual contribution and the technical report are provided separately.*
