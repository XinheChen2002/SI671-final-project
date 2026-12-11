"""SI 671 dashboard: Pearson vs MI stock networks. Reads precomputed files in outputs/ only (no experiment is recomputed)."""
import json
from pathlib import Path
import numpy as np, pandas as pd, networkx as nx
import plotly.express as px, plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / 'outputs'
st.set_page_config(page_title='SI671 Stock Networks', layout='wide')
METHODS = {'Pearson': 'pearson', 'Mutual information': 'mi'}
STRAT = {'random': 'Random', 'pearson_community': 'Pearson community', 'mi_community': 'MI community'}
COL = {'Random': '#8a8a8a', 'Pearson community': '#287D8E', 'MI community': '#D69436'}
PAL = ['#1f77b4', '#aec7e8', '#ff7f0e', '#ffbb78', '#2ca02c', '#98df8a', '#d62728', '#ff9896', '#9467bd', '#c5b0d5', '#8c564b', '#c49c94']

def need(*paths):
    miss = [str(p.relative_to(ROOT)) for p in paths if not p.exists()]
    if miss: st.error('Missing result files: ' + ', '.join(miss) + '. Run the pipeline scripts in src/ first.'); st.stop()

@st.cache_data
def load_all(stamp):   # stamp = latest modification time of outputs/, so the cache refreshes when results are regenerated
    d = {}
    for k in METHODS.values():
        c = pd.read_csv(OUT / f'networks/communities_{k}_2024.csv'); d[f'comm_{k}'] = c
        d[f'edges_{k}'] = pd.read_csv(OUT / f'networks/mst_edges_{k}_2024.csv')
    d['metrics'] = pd.read_csv(OUT / 'portfolios/experiment_metrics_2025.csv')
    d['hold'] = pd.read_csv(OUT / 'portfolios/portfolio_holdings.csv')
    d['nav'] = pd.read_csv(OUT / 'portfolios/portfolio_nav_2025.csv', index_col='date', parse_dates=True)
    d['vd'] = pd.read_csv(OUT / 'portfolios/volatility_decomposition_2025.csv')
    d['vds'] = pd.read_csv(OUT / 'portfolios/volatility_decomposition_summary.csv', index_col='strategy')
    d['ari'] = pd.read_csv(OUT / 'stability/ari_summary.csv')
    d['params'] = json.load(open(OUT / 'networks/network_params_2024.json'))
    d['stab'] = json.load(open(OUT / 'stability/stability_params.json'))
    d['exp'] = json.load(open(OUT / 'portfolios/experiment_params.json'))
    return d

@st.cache_data
def layout(edges_p, edges_m):
    U = nx.Graph(); U.add_edges_from(zip(edges_p.source, edges_p.target)); U.add_edges_from(zip(edges_m.source, edges_m.target))
    return nx.spring_layout(U, seed=671, k=0.35, iterations=300)

need(*[OUT / f for f in ['networks/communities_pearson_2024.csv', 'networks/communities_mi_2024.csv', 'networks/mst_edges_pearson_2024.csv',
      'networks/mst_edges_mi_2024.csv', 'networks/network_params_2024.json', 'portfolios/experiment_metrics_2025.csv',
      'portfolios/portfolio_holdings.csv', 'portfolios/portfolio_nav_2025.csv', 'portfolios/experiment_params.json',
      'portfolios/volatility_decomposition_2025.csv', 'portfolios/volatility_decomposition_summary.csv',
      'stability/ari_summary.csv', 'stability/stability_params.json']])
D = load_all(max(f.stat().st_mtime for f in OUT.rglob('*') if f.is_file()))
nP = len(D['comm_pearson'])

st.title('Network-based stock diversification: Pearson vs Mutual Information')
st.caption(f'{nP} US common stocks · formation period 2024 (252 trading days) · evaluation 2025 (250 days) · '
           f'{D["exp"]["n_trials"]} random portfolios of {D["exp"]["portfolio_size"]} stocks per strategy · CRSP CIZ daily data via WRDS')
tab_over, tab_net, tab_port, tab_stab, tab_notes = st.tabs(['Overview', 'Networks & communities', 'Portfolio comparison', 'Temporal stability', 'Method notes'])

with tab_over:
    s = D['params']['summary']; m = D['metrics']; v = m.groupby('strategy').annualized_volatility.mean() * 100
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Shared MST edges', f'{s["edge_overlap"]["common"]} of 99', f'Jaccard {s["edge_overlap"]["jaccard"]:.2f}', delta_color='off')
    c2.metric('Communities (Pearson / MI)', f'{s["pearson"]["n_communities"]} / {s["mi"]["n_communities"]}')
    c3.metric('Mean 2025 volatility: random', f'{v["random"]:.1f}%')
    c4.metric('Community strategies (Pearson / MI)', f'{v["pearson_community"]:.1f}% / {v["mi_community"]:.1f}%',
              f'{v["pearson_community"] - v["random"]:+.1f} / {v["mi_community"] - v["random"]:+.1f} pp vs random', delta_color='off')
    a = D['ari'].set_index('comparison').ARI
    st.markdown(f"""
**Objective 1: network structure.** The two MSTs share {s['edge_overlap']['common']} edges (Jaccard {s['edge_overlap']['jaccard']:.2f}); partitions agree only moderately (ARI {a['pearson vs MI, 2024']:.2f} in 2024).

**Objective 2: diversification.** Community-based selection had lower 2025 volatility than random selection on average, by about 1 percentage point. Pearson and MI differ by less than 0.3 pp.

**Objective 3: stability.** Cross-year ARI is {a['pearson: 2024 vs 2025 (main)']:.2f} (Pearson) and {a['mi: 2024 vs 2025 (main)']:.2f} (MI), well above chance but far below the same-year agreement across Louvain seeds (about 0.9).

*The 100 trials per strategy reflect stock-selection randomness within one market year (2025), not independent years; differences should not be read as statistically significant.*""")

with tab_net:
    left, right = st.columns([1, 3])
    with left:
        mname = st.radio('Dependence measure', list(METHODS)); k = METHODS[mname]
        comm = D[f'comm_{k}']; nC = comm.community.nunique()
        sizes = comm.community.value_counts().sort_index()
        pick = st.multiselect('Highlight communities (0 = largest)', list(range(nC)), default=[])
        labels = st.checkbox('Show ticker labels', True)
    pos = layout(D['edges_pearson'], D['edges_mi'])
    e = D[f'edges_{k}']; c = comm.set_index('PERMNO')
    ex, ey = [], []
    for r in e.itertuples():
        ex += [pos[r.source][0], pos[r.target][0], None]; ey += [pos[r.source][1], pos[r.target][1], None]
    fig = go.Figure(go.Scatter(x=ex, y=ey, mode='lines', line=dict(width=.8, color='#bbb'), hoverinfo='skip', showlegend=False))
    for cid in range(nC):
        g = comm[comm.community == cid]; dim = bool(pick) and cid not in pick
        fig.add_trace(go.Scatter(x=[pos[p][0] for p in g.PERMNO], y=[pos[p][1] for p in g.PERMNO],
            mode='markers+text' if labels else 'markers', text=g.Ticker if labels else None, textposition='top center', textfont=dict(size=9, color='#222'),
            marker=dict(size=8 + 3 * g.mst_degree, color=PAL[cid % 12], opacity=.15 if dim else 1, line=dict(width=.6, color='white')),
            name=f'C{cid} (n={len(g)})', customdata=np.c_[g.IssuerNm, g.division, g.mst_degree],
            hovertemplate='%{text}<br>%{customdata[0]}<br>%{customdata[1]}<br>MST degree %{customdata[2]}<extra>Community ' + str(cid) + '</extra>' if labels else None))
    fig.update_layout(height=640, margin=dict(l=0, r=0, t=10, b=0), xaxis=dict(visible=False), yaxis=dict(visible=False), plot_bgcolor='white', paper_bgcolor='white', legend=dict(title='Community', font=dict(color='#222'), title_font=dict(color='#222')))
    with right: st.plotly_chart(fig, use_container_width=True)
    st.caption('Node positions are shared between the Pearson and MI views. Community numbers are ordered by size and are not comparable across methods.')
    c1, c2 = st.columns(2)
    with c1:
        st.subheader('Community sizes'); st.plotly_chart(px.bar(x=sizes.index.astype(str), y=sizes.values, labels={'x': 'Community', 'y': 'Stocks'}, color_discrete_sequence=['#287D8E']).update_layout(height=300, margin=dict(t=10)), use_container_width=True)
    with c2:
        st.subheader('Industry mix'); ct = pd.crosstab(comm.community, comm.division).reset_index().melt('community', var_name='SIC division', value_name='stocks')
        st.plotly_chart(px.bar(ct, x=ct.community.astype(str), y='stocks', color='SIC division', labels={'x': 'Community'}).update_layout(height=300, margin=dict(t=10)), use_container_width=True)
    st.subheader('Community members')
    sel = pick or list(range(nC))
    st.dataframe(comm[comm.community.isin(sel)].sort_values(['community', 'Ticker'])[['community', 'Ticker', 'IssuerNm', 'division', 'mst_degree', 'PERMNO']], hide_index=True, use_container_width=True)

with tab_port:
    m = D['metrics'].assign(Strategy=lambda d: d.strategy.map(STRAT))
    metric = st.selectbox('Metric', {'annualized_volatility': 'Annualized volatility', 'cumulative_return': 'Cumulative return',
                                      'max_drawdown': 'Maximum drawdown', 'return_to_volatility_rf0': 'Return / volatility (not a Sharpe ratio)',
                                      'formation_mean_pairwise_corr': 'Mean pairwise correlation (2024, holdings)'}.keys(),
                          format_func=lambda x: {'annualized_volatility': 'Annualized volatility', 'cumulative_return': 'Cumulative return',
                                                 'max_drawdown': 'Maximum drawdown', 'return_to_volatility_rf0': 'Return / volatility (not a Sharpe ratio)',
                                                 'formation_mean_pairwise_corr': 'Mean pairwise correlation (2024, holdings)'}[x])
    c1, c2 = st.columns(2)
    with c1: st.plotly_chart(px.box(m, x='Strategy', y=metric, color='Strategy', points='all', color_discrete_map=COL, category_orders={'Strategy': list(COL)}).update_layout(height=420, showlegend=False), use_container_width=True)
    with c2: st.plotly_chart(px.scatter(m, x='annualized_volatility', y='cumulative_return', color='Strategy', color_discrete_map=COL, opacity=.6,
                                        labels={'annualized_volatility': 'Annualized volatility', 'cumulative_return': 'Cumulative return'}).update_layout(height=420), use_container_width=True)
    summ = m.groupby('Strategy')[metric].describe(percentiles=[.1, .5, .9]).loc[list(COL)].round(4)
    st.dataframe(summ, use_container_width=True)
    st.subheader('Stock volatility and portfolio-to-stock volatility ratio (post-hoc, descriptive)')
    st.caption('Each portfolio\'s 2025 volatility = (mean 2025 volatility of its 20 holdings) x (portfolio volatility / that mean). '
               'The ratio is not a pure correlation measure: it also reflects dispersion of stock volatilities, weight drift and post-exit cash. '
               'The gap to random is split with strategy means (not pairs), random ratio as reference for the stock-volatility component and the interaction assigned to the ratio component; '
               'the reverse order is in the CSV (*_alt) and changes the components by about 0.02 pp. '
               'Descriptive, one evaluation year, no significance test. Cash-adjusted returns: FL and LNW count as 0% after exit.')
    vd = D['vd'].assign(Strategy=lambda d: d.strategy.map(STRAT)); vds = D['vds']
    VQ = {'sv_2024': "Holdings' mean stock volatility, 2024 (formation)", 'sv_2025': "Holdings' mean stock volatility, 2025 (realized)",
          'ratio': 'Portfolio-to-stock volatility ratio, 2025'}
    q = st.selectbox('Quantity', list(VQ), format_func=VQ.get, key='vd_q')
    e1, e2 = st.columns(2)
    e1.plotly_chart(px.box(vd, x='Strategy', y=q, color='Strategy', points='all', color_discrete_map=COL, category_orders={'Strategy': list(COL)},
                           labels={q: VQ[q]}).update_layout(height=380, showlegend=False), use_container_width=True)
    dec = vds.drop(index='random')[['stock_volatility_component_pts', 'ratio_component_pts', 'gap_vs_random_pts']]
    dec.index = dec.index.map(STRAT)
    fb = go.Figure()
    for col, name, colr in [('stock_volatility_component_pts', 'Stock-volatility component', '#14213D'), ('ratio_component_pts', 'Volatility-ratio component', '#7FB5C0')]:
        fb.add_bar(x=dec.index, y=dec[col], name=name, marker_color=colr)
    fb.update_layout(barmode='relative', height=380, yaxis_title='Gap vs random (percentage points)', title='Descriptive decomposition of the volatility gap vs random')
    e2.plotly_chart(fb, use_container_width=True)
    st.dataframe(vds.assign(**{c: vds[c] * 100 for c in ['sv_2024', 'sv_2025', 'ratio', 'annualized_volatility']}).rename(index=STRAT).round(2)
                 .rename(columns={'sv_2024': 'stock vol 2024 (%)', 'sv_2025': 'stock vol 2025 (%)', 'ratio': 'portfolio-to-stock vol ratio (%)',
                                  'annualized_volatility': 'portfolio vol 2025 (%)', 'gap_vs_random_pts': 'gap vs random (pp)',
                                  'stock_volatility_component_pts': 'stock-volatility component (pp)', 'ratio_component_pts': 'volatility-ratio component (pp)', 'sum_pts': 'sum (pp)',
                                  'stock_volatility_component_alt_pts': 'stock-vol. component, reverse order (pp)', 'ratio_component_alt_pts': 'ratio component, reverse order (pp)'}),
                 use_container_width=True)
    st.subheader('Inspect one portfolio')
    s1, s2 = st.columns(2)
    strat = s1.selectbox('Strategy', list(STRAT), format_func=STRAT.get); trial = s2.number_input('Trial', 0, D['exp']['n_trials'] - 1, 0)
    eid = f'{strat}_{int(trial):03d}'
    h = D['hold'][D['hold'].experiment == eid].merge(D['comm_pearson'][['PERMNO', 'community']].rename(columns={'community': 'Pearson community'}), on='PERMNO') \
        .merge(D['comm_mi'][['PERMNO', 'community', 'IssuerNm']].rename(columns={'community': 'MI community'}), on='PERMNO')
    r1, r2 = st.columns([1, 1])
    r1.dataframe(h[['Ticker', 'IssuerNm', 'Pearson community', 'MI community', 'initial_weight']], hide_index=True, use_container_width=True)
    r2.plotly_chart(px.line(D['nav'][eid], labels={'value': 'NAV (start = 1)', 'date': ''}).update_layout(height=320, showlegend=False, title=eid), use_container_width=True)
    st.caption('Buy-and-hold from initial equal weights; two stocks (FL, LNW) exit in 2025 and their value is held as zero-return cash thereafter.')

with tab_stab:
    ari = D['ari'].set_index('comparison')
    rows = pd.DataFrame({'Measure': ['Pearson', 'MI'],
        'Cross-year ARI (2024 vs 2025)': [ari.ARI['pearson: 2024 vs 2025 (main)'], ari.ARI['mi: 2024 vs 2025 (main)']],
        'Both years rebuilt on common set': [ari.ARI['pearson: 2024 vs 2025 (rebuilt on common set)'], ari.ARI['mi: 2024 vs 2025 (rebuilt on common set)']],
        'Same-year agreement across Louvain seeds (2024)': [ari.ARI['pearson 2024: Louvain seed noise (mean pairwise, 20 seeds)'], ari.ARI['mi 2024: Louvain seed noise (mean pairwise, 20 seeds)']],
        'Same-year agreement across Louvain seeds (2025)': [ari.ARI['pearson 2025: Louvain seed noise (mean pairwise, 20 seeds)'], ari.ARI['mi 2025: Louvain seed noise (mean pairwise, 20 seeds)']]}).set_index('Measure')
    st.write(f'Common stock set: **{D["stab"]["n_common"]}** stocks (excluded because they exit in 2025: {", ".join(D["stab"]["excluded"].values())}). '
             'Retrospective analysis; 2025 communities were not used to build any portfolio.')
    st.plotly_chart(px.bar(rows.reset_index().melt('Measure', var_name='Comparison', value_name='ARI'), x='Measure', y='ARI', color='Comparison', barmode='group').update_layout(height=380, yaxis_range=[0, 1]), use_container_width=True)
    st.dataframe(rows.round(3), use_container_width=True)
    kk = METHODS[st.radio('Membership table', list(METHODS), horizontal=True, key='stab_m')]
    ct = pd.read_csv(OUT / f'stability/contingency_{kk}.csv', index_col=0)
    st.plotly_chart(px.imshow(ct, text_auto=True, color_continuous_scale='Blues', labels=dict(x='2025 community', y='2024 community')).update_layout(height=420), use_container_width=True)

with tab_notes:
    p = D['params']
    st.markdown(f"""
**Returns:** daily CRSP total return, networks use ln(1+r). **Pearson distance:** √(2(1−ρ)). **MI:** 5 equal-frequency bins per stock, natural log; distance = max(M) − M (max over the whole matrix).
**MST:** Kruskal, deterministic tie-breaking. **Louvain:** weights = 1/distance, resolution {p['louvain']['resolution']}, seed {p['louvain']['seed']}, {p['louvain']['library']}.
**Selection:** 20 stocks, equal community quotas (remainder to the largest communities), random without replacement inside a community; baseline draws 20 at random from all {nP}.
**Evaluation:** 2025, initial equal weights, buy-and-hold, after exit, proceeds are held in cash earning a zero return; volatility annualised with 252 days. Return/vol = cumulative 2025 return divided by annualized volatility, calculated for each portfolio and then averaged; this is not a Sharpe ratio.

**Limitations:** single evaluation year; large/mid-cap, liquidity-filtered universe of {nP} stocks; MI estimated with coarse binning; the exact Louvain weight inversion is not specified in the reference paper (Kitanovski et al., 2025) and is our choice; no transaction costs; exit-to-cash is a simplified valuation rule.
""")
    st.json(p['formulas'])
