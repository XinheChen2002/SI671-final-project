"""Portfolio selection strategies. Inputs are 2024 communities only; no evaluation-period data is read here."""
import numpy as np, pandas as pd

P = 20

def community_quota(sizes, p=P, rng=None):
    """sizes: dict community -> number of available stocks. Returns dict community -> quota (sum == p).
    Rules: Q<=p: floor(p/Q) each, remainder to largest communities; Q>p: one each to the p largest.
    Ties in size are broken by a seeded random permutation. Capacity shortfalls are redistributed one slot
    at a time to communities with spare capacity, largest-remaining-capacity first (ties random)."""
    rng = rng or np.random.default_rng(0)
    if sum(sizes.values()) < p: raise ValueError(f'pool has {sum(sizes.values())} stocks, need {p}')
    keys = list(sizes); tiebreak = dict(zip(keys, rng.permutation(len(keys))))
    order = sorted(keys, key=lambda k: (-sizes[k], tiebreak[k]))      # largest first
    Q = len(order); quota = {k: 0 for k in keys}
    if Q >= p:
        for k in order[:p]: quota[k] = 1
    else:
        base, rem = divmod(p, Q)
        for i, k in enumerate(order): quota[k] = base + (1 if i < rem else 0)
    # capacity: cap at community size, redistribute surplus
    surplus = 0
    for k in keys:
        if quota[k] > sizes[k]: surplus += quota[k] - sizes[k]; quota[k] = sizes[k]
    while surplus > 0:
        spare = [k for k in order if sizes[k] - quota[k] > 0]
        if not spare: raise ValueError('cannot allocate quota')
        k = max(spare, key=lambda k: (sizes[k] - quota[k], -order.index(k)))
        quota[k] += 1; surplus -= 1
    assert sum(quota.values()) == p and all(quota[k] <= sizes[k] for k in keys)
    return quota

def select_community(communities, rng, p=P):
    """communities: Series PERMNO -> community label. Random without replacement inside each community."""
    sizes = communities.value_counts().to_dict()
    quota = community_quota(sizes, p, rng)
    chosen = []
    for k, n in sorted(quota.items()):
        if n: chosen += list(rng.choice(np.sort(communities.index[communities == k].to_numpy()), size=n, replace=False))
    assert len(chosen) == p == len(set(chosen))
    return [int(x) for x in chosen]

def select_random(pool, rng, p=P):
    pool = np.sort(np.asarray(list(pool)))
    if len(pool) < p: raise ValueError(f'pool has {len(pool)} stocks, need {p}')
    return [int(x) for x in rng.choice(pool, size=p, replace=False)]
