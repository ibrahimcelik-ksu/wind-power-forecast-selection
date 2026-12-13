"""Transformer rows for Tables VII, VIII, X, XI and XII of the paper. Same resampling as summary.py (circular seven-day blocks
within each test year, 2,000 replicates, seed 76431 per farm)."""
from pathlib import Path
import numpy as np, pandas as pd, json
D = Path(__file__).resolve().parent
sites = ['Penmanshiel', 'Kelmarsh', 'HillofTowie']
PAIRS = [('fixed', 'model'), ('fixed', 'persist'), ('c0595', 'model'), ('c1090', 'model'), ('c2080', 'model'), ('c1090', 'equal'),
         ('c1090', 'fixed')]
LEVELS = ['persist', 'model', 'fixed', 'c1090', 'equal']
def agg(site, years, quarter):
    rng = np.random.default_rng(76431); N = 0; bn = np.zeros(2000); S = np.zeros((len(PAIRS), 6)); boot = np.zeros((2000, len(PAIRS), 6))
    lev = {k: np.zeros(6) for k in LEVELS}; K = 0
    for y in years:
        z = np.load(D / 'daily' / f'{site}_{y}.npz')
        ix = np.flatnonzero(z['n']); sl = slice(ix.min(), ix.max() + 1); n = z['n'][sl]; L = len(n)
        dif = np.stack([(z[a] - z[b])[sl] for a, b in PAIRS], axis=1)
        starts = rng.integers(L, size=(2000, (L + 6) // 7)); idx = ((starts[:, :, None] + np.arange(7)) % L).reshape(2000, -1)[:, :L]
        w = np.zeros((2000, L)); np.add.at(w, (np.arange(2000)[:, None], idx), 1)
        N += n.sum(); bn += w @ n; S += dif.sum(0); boot += (w @ dif.reshape(L, -1)).reshape(boot.shape)
        for k in LEVELS: lev[k] += z[k][sl].sum(0)
        K += z['k'].sum()
    est = S / N; lo, hi = np.quantile(boot / bn[:, None, None], [.025, .975], axis=0)
    out = {'origins': int(N), 'use': float(K / N)}
    for i, (a, b) in enumerate(PAIRS): out[f'{a}-{b}'] = [float(est[i, 5]), float(lo[i, 5]), float(hi[i, 5])]
    for k in LEVELS: out['MAE_' + k] = float(lev[k][5] / N)
    return out
res = {}
for s in sites:
    res[s] = {'annual': agg(s, range(2017, 2027 if s == 'HillofTowie' else 2025), False), 'q4': agg(s, [2016], True)}
json.dump(res, open(D / 'tables_tf.json', 'w'), indent=1)
for s in sites:
    for p in ('annual', 'q4'):
        r = res[s][p]; print(s, p, r['origins'], 'use %.1f' % (100 * r['use']), {k: np.round(v, 2).tolist() if isinstance(v, list) else round(v, 2) for k, v in r.items() if k not in ('origins', 'use')})
