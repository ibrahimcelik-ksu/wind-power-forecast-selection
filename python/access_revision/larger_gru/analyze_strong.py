"""Inference for the larger-GRU robustness check (PROTOCOL.md), with the bootstrap and daily-loss test of curve_test/analyze.py."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm
D = Path(__file__).resolve().parent
rows = []; wrows = []
for site in ['Penmanshiel', 'Kelmarsh', 'HillofTowie']:
    files = sorted((D / 'daily').glob(site + '_*.npz')); assert len(files) == {'Penmanshiel': 8, 'Kelmarsh': 8, 'HillofTowie': 10}[site]
    blocks = []; rng = np.random.default_rng(945)
    for path in files:
        with np.load(path) as z:
            n = z['n']; s = np.flatnonzero(n); sl = slice(s[0], s[-1] + 1); n = n[sl]
            start = rng.integers(len(n), size=(2000, (len(n) + 6) // 7)); idx = ((start[:, :, None] + np.arange(7)) % len(n)).reshape(2000, -1)[:, :len(n)]
            w = np.zeros((2000, len(n))); np.add.at(w, (np.arange(2000)[:, None], idx), 1)
            blocks.append((int(path.stem[-4:]), n, w, {k: z[k][sl] for k in ('Persist', 'S_always', 'S_fixed', 'S_c1090', 'S_equal', 'G8_always', 'G8_fixed', 'G8_c1090')}))
            wrows.append([site, int(path.stem[-4:]), *z['epochs']])
    N = sum(n.sum() for _, n, _, _ in blocks); bn = sum(w @ n for _, n, w, _ in blocks)
    def score(x): return np.stack([x[..., 0], np.sqrt(x[..., 1])], axis=-1)
    pt = {}; boot = {}
    for k in blocks[0][-1]:
        pt[k] = score(sum(z[k].sum(0) for _, _, _, z in blocks) / N)
        boot[k] = score((sum(w @ np.nan_to_num(z[k]).reshape(len(n), 12) for _, n, w, z in blocks) / bn[:, None]).reshape(2000, 6, 2))
    for a, b in [('S_fixed', 'S_always'), ('S_c1090', 'S_always'), ('S_always', 'G8_always'), ('S_always', 'Persist'), ('S_c1090', 'S_equal'), ('S_c1090', 'S_fixed'), ('G8_fixed', 'G8_always'), ('G8_c1090', 'G8_always')]:
        d = pt[a] - pt[b]; lim = np.quantile(boot[a] - boot[b], [.025, .975], axis=0)
        for j in range(6):
            var = 0
            for _, n, _, z in blocks:
                u = z[a][:, j, 0] - z[b][:, j, 0] - n * d[j, 0]; var += u @ u + sum(2 * (1 - h / 7) * (u[h:] @ u[:-h]) for h in range(1, 7))
            p = 2 * norm.sf(abs(d[j, 0]) * N / np.sqrt(var)) if var > 0 else 1.
            rows.append([site, a, b, 10 * (j + 1), N, pt[a][j, 0], pt[b][j, 0], d[j, 0], lim[0, j, 0], lim[1, j, 0], d[j, 1], p])
r = pd.DataFrame(rows, columns='site forecast ref lead n MAE ref_MAE dMAE lo hi dRMSE p'.split())
m = r.forecast.isin(['S_fixed', 'S_c1090']) & (r.ref == 'S_always') & (r.lead == 60)
v = r.loc[m, 'p'].to_numpy(); q = np.argsort(v); adj = np.empty(len(v)); adj[q] = np.minimum(1, np.maximum.accumulate(v[q] * np.arange(len(v), 0, -1)))
r.loc[m, 'p_holm'] = adj
r.to_csv(D / 'scores.csv', index=False)
wt = pd.DataFrame(wrows, columns=['site', 'year', 'e17', 'e41', 'e73']); wt.to_csv(D / 'epochs.csv', index=False)
pd.set_option('display.width', 200)
print(r[r.lead == 60][['site', 'forecast', 'ref', 'MAE', 'ref_MAE', 'dMAE', 'lo', 'hi', 'dRMSE', 'p', 'p_holm']].round(3).to_string(index=False))
print(wt.groupby('site')[['e17','e41','e73']].agg(['min','median','max']))
