"""Transformer encoder on the operator records, same origins, splits, seeds and training budget as the source GRU."""
import pandas as pd, numpy as np, torch, torch.nn as nn, math, json
torch.set_num_threads(4)
s = pd.read_csv('operator_records_10min.csv', parse_dates=['timestamp']).set_index('timestamp')[['active_power_kW', 'wind_speed_ms']]
s.columns = ['P', 'W']
s = s[~s.index.duplicated()].asfreq('10min'); L, H = 24, 6
class TF(nn.Module):
    def __init__(s_, dm=16, nh=2, ff=32):
        super().__init__(); s_.inp = nn.Linear(4, dm); s_.pos = nn.Parameter(torch.zeros(1, L, dm))
        s_.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(dm, nh, ff, dropout=0.0, batch_first=True), 1)
        s_.o = nn.Linear(dm, 6)
    def forward(s_, x): return s_.o(s_.enc(s_.inp(x) + s_.pos)[:, -1])
def run(a, b, c, e, C, loss):
    x = s.loc[a:pd.Timestamp(e) - pd.Timedelta('10min')]; P, Wd = x.P.values, x.W.values; n = len(x); t = x.index
    X = np.zeros((n, L, 4), np.float32); Y = np.full((n, H), np.nan); ok = np.zeros(n, bool)
    for i in range(L - 1, n - H):
        hp, hw, fut = P[i - L + 1:i + 1], Wd[i - L + 1:i + 1], P[i + 1:i + H + 1]
        if np.isfinite(hp).all() and np.isfinite(hw).all() and np.isfinite(fut).all():
            ok[i] = True; X[i, :, 0] = hp / C; X[i, :, 1] = hw; Y[i] = (fut - P[i]) / C
    tend = t + pd.Timedelta(minutes=60)
    tr = np.where(ok & (tend < pd.Timestamp(b)))[0][::3]; va = ok & (t >= b) & (tend < pd.Timestamp(c)); te = ok & (t >= c)
    mu = X[tr][:, :, :2].reshape(-1, 2).mean(0); sd = X[tr][:, :, :2].reshape(-1, 2).std(0)
    Z = X.copy(); Z[:, :, :2] = (Z[:, :, :2] - mu) / sd
    T = lambda m: torch.tensor(Z[m]); Yt = lambda m: torch.tensor(Y[m], dtype=torch.float32)
    lf = (lambda p, y: ((p - y) ** 2).mean()) if loss == 'mse' else (lambda p, y: (p - y).abs().mean())
    pte, pva = [], []
    for seed in (17, 41, 73):
        torch.manual_seed(seed); np.random.seed(seed)
        m = TF(); opt = torch.optim.Adam(m.parameters(), 0.002)
        Xtr, Ytr, Xva, Yva = T(tr), Yt(tr), T(va), Yt(va); best = (1e9, None); g = torch.Generator().manual_seed(seed)
        for ep in range(10):
            m.train(); perm = torch.randperm(len(Xtr), generator=g)
            for i in range(0, len(Xtr), 192):
                j = perm[i:i + 192]; opt.zero_grad(); l = lf(m(Xtr[j]), Ytr[j]); l.backward(); opt.step()
            m.eval()
            with torch.no_grad(): v = lf(m(Xva), Yva).item()
            if v < best[0]: best = (v, {k: q.clone() for k, q in m.state_dict().items()})
        m.load_state_dict(best[1])
        with torch.no_grad():
            pte.append(np.clip(P[te][:, None] / C + m(T(te)).numpy(), 0, 1.05))
            pva.append(np.clip(P[va][:, None] / C + m(T(va)).numpy(), 0, 1.05))
    out = {}
    for name, msk, pr in (('test', te, pte), ('val', va, pva)):
        f = np.mean(pr, 0) * C; obs = Y[msk] * C + P[msk][:, None]
        out[name] = dict(t=t[msk], f=f, obs=obs, per=np.repeat(P[msk][:, None], 6, 1), w=Wd[msk])
    return out
SPL = {'1.5MW': ('2016-04-17', '2016-12-01', '2017-01-01', '2017-04-01', 1500.), '2.5MW': ('2017-04-17', '2017-12-01', '2018-01-01', '2018-04-01', 2500.)}
res = {}
for loss in ('mae', 'mse'):
    for per, sp in SPL.items():
        o = run(*sp, loss); res[(loss, per)] = o
        te = o['test']; print(loss, per, 'n', len(te['t']), 'MAE %.2f' % np.abs(te['f'][:, 5] - te['obs'][:, 5]).mean(), flush=True)
import pickle; pickle.dump(res, open('tf_res.pkl', 'wb'))
