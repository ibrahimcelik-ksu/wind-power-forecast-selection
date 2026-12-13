"""All Transformer statistics reported in the manuscript. Bootstrap: 2,000 circular seven-day blocks within each winter,
same resampled days for every contrast of one turbine period (seed 2024)."""
import pickle, numpy as np, pandas as pd, json
res = pickle.load(open('tf_res.pkl', 'rb'))
def boot(t, diff, B=2000):
    rng = np.random.default_rng(2024)
    day = pd.DatetimeIndex(t).normalize(); days = np.array(sorted(set(day)))
    idx = pd.Index(days).get_indexer(day); D = len(days)
    s = np.bincount(idx, diff, D); c = np.bincount(idx, minlength=D)
    reps = []
    for _ in range(B):
        st = rng.integers(0, D, int(np.ceil(D / 7))); pick = (st[:, None] + np.arange(7)).ravel()[:D] % D
        reps.append(s[pick].sum() / c[pick].sum())
    return [float(s.sum() / c.sum()), float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))]
out = {}
for (loss, per), o in res.items():
    te = o['test']; w = te['w']; mid = (w >= 5) & (w < 11)
    for h in range(6):
        f, obs, p = te['f'][:, h], te['obs'][:, h], te['per'][:, h]
        am, ap = np.abs(f - obs), np.abs(p - obs); af = np.abs(np.where(mid, f, p) - obs)
        L = (h + 1) * 10
        out[f'{loss}|{per}|{L}|MAE'] = float(am.mean()); out[f'{loss}|{per}|{L}|RMSE'] = float(np.sqrt(((f - obs) ** 2).mean()))
        out[f'{loss}|{per}|{L}|vsP'] = boot(te['t'], am - ap)
        if loss == 'mae':
            out[f'{loss}|{per}|{L}|fixP'] = boot(te['t'], af - ap); out[f'{loss}|{per}|{L}|fixC'] = boot(te['t'], af - am)
    f, obs, p = te['f'][:, 5], te['obs'][:, 5], te['per'][:, 5]; d = np.abs(f - obs) - np.abs(p - obs)
    for name, m in (('low', w < 5), ('mid', mid), ('high', w >= 11)):
        out[f'{loss}|{per}|band|{name}'] = [float(d[m].mean()), int(m.sum())]
    va = o['val']; fv, ov, pv, wv = va['f'][:, 5], va['obs'][:, 5], va['per'][:, 5], va['w']; dv = np.abs(fv - ov) - np.abs(pv - ov)
    out[f'{loss}|{per}|dec'] = [float(dv[m].mean()) for m in (wv < 5, (wv >= 5) & (wv < 11), wv >= 11)]
json.dump(out, open('tf_final.json', 'w'), indent=0)
for k in sorted(out):
    if '|60|' in k or 'band' in k or 'dec' in k: print(k, np.round(out[k], 2))
