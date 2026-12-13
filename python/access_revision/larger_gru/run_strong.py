"""Larger-GRU robustness check (protocol: access_revision/larger_gru/PROTOCOL.md): width 32, up to 20 epochs, 12,288 training
histories; everything else as in the external experiment. Writes daily error sums to access_revision/larger_gru/daily."""
from pathlib import Path
import sys, ast
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from threadpoolctl import threadpool_limits
B = Path(__file__).resolve().parent.parent  # access_revision/
sys.path[:0] = [str(B / 'benchmark'), str(B.parent / 'validation/code')]
from folds import CAP, get_year, sample_balanced
import gru_losses as gl
from gru_losses import predict
import copy
scope = dict(np=np, pd=pd, IsotonicRegression=IsotonicRegression)
_src = (B / 'curve_test/experiment.py').read_text()
for _n in ast.parse(_src).body:
    if isinstance(_n, ast.FunctionDef) and _n.name in ('operating_bands', 'summarize'):
        exec(compile(ast.Module(body=[_n], type_ignores=[]), 'exp', 'exec'), scope)
operating_bands, summarize = scope['operating_bands'], scope['summarize']
GRID = np.round(np.arange(0, 1.0001, 0.05), 2)
OUT = Path(__file__).resolve().parent / 'daily'
WIDTH, EPOCHS, NTRAIN = 32, 20, 12288
def initialize(kind, seed):
    rng = np.random.default_rng(seed); width = WIDTH
    def block(gates): return [rng.normal(0, 1 / np.sqrt(width + 4), (width + 4, width * gates)), np.zeros(width * gates)]
    params = block(2) + block(1)
    return [a.astype(np.float32) for a in params + [rng.normal(0, .02, (width, 6)), np.zeros(6)]]
def train(x, y, xv, yv, kind, seed, loss):
    # identical to gru_losses.train except the width and the number of epochs
    params = initialize(kind, seed); m = [np.zeros_like(q) for q in params]; v = copy.deepcopy(m)
    best = np.inf; step = 0; rng = np.random.default_rng(43)
    for epoch in range(1, EPOCHS + 1):
        batches = rng.permutation(len(x))
        for i in range(0, len(x), 192):
            idx = batches[i:i + 192]; grad = gl.gradients(x[idx], y[idx], params, kind, loss); step += 1
            for j, g in enumerate(grad):
                m[j] = .9 * m[j] + .1 * g; v[j] = .999 * v[j] + .001 * g * g
                params[j] -= .002 * (m[j] / (1 - .9 ** step)) / (np.sqrt(v[j] / (1 - .999 ** step)) + 1e-8)
        val = gl.objective(predict(xv, params, kind) - yv, loss)
        if val < best: best = val; checkpoint = copy.deepcopy(params); best_epoch = epoch
    return checkpoint, best_epoch

def band_index(wind, ids, curves):
    band = np.zeros(len(wind), int)
    for uid in np.unique(ids):
        lo, hi = curves.get(uid, {}).get('c1090', (np.nan, np.nan))
        if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi): lo, hi = 5., 11.
        m = ids == uid
        band[m] = np.where(wind[m] < lo, 0, np.where(wind[m] < hi, 1, 2))
    return band

def fit_weights(pv, bv, yv, band):
    W = np.zeros((3, 6))
    for j in range(6):
        def best(sel):
            err = [np.abs(bv[sel, 0] + w * (pv[sel, j] - bv[sel, 0]) - yv[sel, j]).mean() for w in GRID]
            return GRID[int(np.argmin(err))]          # argmin returns the first (smallest) weight on ties
        allw = best(np.ones(len(band), bool))
        for k in range(3):
            sel = band == k
            W[k, j] = best(sel) if sel.any() else allw
    return W

def run(tag):
    out = OUT / (tag + '.npz')
    if out.exists(): return tag + ' exists'
    site, yr = tag.rsplit('_', 1); yr = int(yr); cap = CAP[site]
    x, y, b, t, u = get_year(B / 'run', site, yr - 1); xt, yy, bb, t2, test_ids = get_year(B / 'run', site, yr)
    split = np.datetime64(f'{yr}-01-01') - np.timedelta64(28, 'D')
    tr = sample_balanced(t + np.timedelta64(60, 'm') < split, u, NTRAIN); va = sample_balanced(t >= split, u, 1536)
    eligible = t + np.timedelta64(60, 'm') < split
    curves = {k: operating_bands(x[eligible & (u == k), -1, 1], b[eligible & (u == k)]) for k in np.unique(u)}
    mu = x[tr].mean((0, 1), dtype='float64'); sd = x[tr].std((0, 1), dtype='float64').clip(.000001)
    def scale(z): return ((z - mu) / sd).astype('f').reshape(len(z), 48)
    X, V, T = scale(x[tr]), scale(x[va]), scale(xt); Y = y[tr]
    bv = b[va, None]; bt = bb[:, None]; yv = y[va] + bv; yt = yy + bt
    wb = x[va, -1, 1]; wt = xt[:, -1, 1]; date = pd.DatetimeIndex(t2)
    day = (date.normalize() - pd.Timestamp(f'{yr}-01-01')).days.to_numpy()
    def pad(v): return np.pad(v.reshape(len(v), 24, 2), ((0, 0), (0, 0), (0, 2)))
    pt, epochs = [], []
    with threadpool_limits(1):
        for seed in (17, 41, 73):
            ck, e = train(pad(X), Y, pad(V), y[va], 'GRU', seed, 'MAE'); epochs.append(e)
            pt.append(np.clip(bt + predict(pad(T), ck, 'GRU'), 0, 1.05))
    gr = np.mean(pt, 0)
    tband = band_index(wt, test_ids, curves)
    fixed = (wt >= 5) & (wt < 11); c1090 = tband == 1
    ap = np.abs(bt - yt); dif = np.abs(gr - yt) - ap
    k = np.bincount(day, weights=c1090, minlength=len(np.bincount(day))); n = np.bincount(day)
    rate = (k / np.maximum(n, 1))[day]
    a = {'n': n, 'Persist': summarize(day, bt, yt, cap), 'S_always': summarize(day, gr, yt, cap),
         'S_fixed': summarize(day, np.where(fixed[:, None], gr, bt), yt, cap),
         'S_c1090': summarize(day, np.where(c1090[:, None], gr, bt), yt, cap), 'epochs': np.array(epochs)}
    eq = ap + rate[:, None] * dif
    a['S_equal'] = np.stack([np.column_stack([np.bincount(day, weights=eq[:, j] * cap), np.full(len(n), np.nan)]) for j in range(6)], axis=1)
    old = np.load((B / 'curve_test/daily') / (tag + '.npz'))
    np.testing.assert_allclose(a['Persist'], old['Persist'], rtol=1e-6, atol=.02)
    a['G8_always'] = old['GRU_always']; a['G8_c1090'] = old['GRU_c1090']; a['G8_fixed'] = old['GRU_fixed']
    ref = np.load((B / 'frequency/daily') / (tag + '.npz'))
    np.testing.assert_array_equal(n, ref['n']); np.testing.assert_array_equal(k, ref['active'])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **a)
    return f'{tag} n={len(day)} epochs={epochs} dMAE60(S-G8)={(a["S_always"][:,5,0].sum()-a["G8_always"][:,5,0].sum())/n.sum():.2f}'

TAGS = [f'{s}_{y}' for s in CAP for y in range(2017, 2027 if s == 'HillofTowie' else 2025)]
if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    tags = sys.argv[1:] or TAGS
    with ProcessPoolExecutor(int(__import__('os').environ.get('NPROC', '4'))) as pool:
        for r in pool.map(run, tags): print(r, flush=True)
