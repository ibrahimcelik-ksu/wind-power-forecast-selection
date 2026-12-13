"""LightGBM rows of Table IV (source installation). Run from this folder after prepare_local.py:
    python prepare_local.py path/to/operator.xlsx
    python lightgbm_source.py
One LightGBM 4.7.0 ensemble per lead: 100 trees, at most 15 leaves, learning rate 0.03, seed 17.
LightGBM-MSE uses objective 'regression' and LightGBM-MAE 'regression_l1', with otherwise identical settings.
Forecasts are clipped to [0, 1.05] per unit, as for all models. Prints the one-hour test MAE and RMSE in kW."""
import sys
import numpy as np, pandas as pd
from lightgbm import LGBMRegressor
sys.path.insert(0, 'validation/code')
from benchmark import windows
for site, year, cap in [('A15', 2017, 1500), ('A25', 2018, 2500)]:
    x, y, base, target, w, ix, _, (tr, va, te) = windows(pd.read_pickle(f'validation/data/{site}.pkl'), cap, year - 1)
    xx = x[:, :, :2].reshape(len(x), 48)
    for name, objective in [('LightGBM-MSE', 'regression'), ('LightGBM-MAE', 'regression_l1')]:
        model = LGBMRegressor(objective=objective, n_estimators=100, num_leaves=15, learning_rate=.03,
                              n_jobs=1, verbosity=-1, random_state=17).fit(xx[tr], y[tr][:, 5])
        f = np.clip(base[te, 0] + model.predict(xx[te]), 0, 1.05) * cap; o = target[te][:, 5] * cap
        print(f'{site} {name}: MAE {np.mean(abs(f - o)):.2f} kW, RMSE {np.sqrt(np.mean((f - o) ** 2)):.2f} kW')
