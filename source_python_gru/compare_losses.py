"""Control for the training objective using identical GRU architecture and chronological splits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from transfer_study import read_turbine
from gru_losses import check_gradient, run
import numpy as np
import pandas as pd


def score(truth, prediction):
    error = prediction - truth
    return np.sqrt(np.mean(error ** 2)), np.mean(np.abs(error))


def paired_ci(index, truth, prediction, persistence):
    e = prediction - truth
    p = persistence - truth
    daily = pd.DataFrame({'model_sq': e*e, 'model_abs': abs(e),
                          'reference_sq': p*p, 'reference_abs': abs(p),
                          'n': 1}, index=index).resample('D').sum().to_numpy()
    rng = np.random.default_rng(2026)
    days = len(daily)
    starts = rng.integers(days, size=(2000, (days+6)//7))
    selected = ((starts[:,:,None]+np.arange(7)) % days).reshape(2000,-1)[:,:days]
    sq, ab, ref_sq, ref_ab, n = daily[selected].sum(axis=1).T
    dr = np.sqrt(sq/n)-np.sqrt(ref_sq/n)
    da = (ab-ref_ab)/n
    return [*np.quantile(dr,[.025,.975]), *np.quantile(da,[.025,.975])]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('workbook',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--jobs',type=int,default=4)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for loss in ['MSE','MAE']:
        check_gradient('GRU',loss)
    d = read_turbine(args.workbook)
    # The original base model uses only power and wind. Both spare channels are zero.
    d = d.assign(temp=np.nan,press=np.nan)
    with TemporaryDirectory() as path:
        work=Path(path)
        cache = work/'data.pkl'
        d.to_pickle(cache)
        jobs=[(year,'GRU','Base',cache,work,loss) for year in (2016,2017) for loss in ('MSE','MAE')]
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(run,jobs))
        records=[]
        for year,capacity in ((2016,1500),(2017,2500)):
            baseline_data=None
            for label in ('MSE','MAE'):
                with np.load(work/f'{year}_GRU_{label}.npz') as preds:
                    index=pd.DatetimeIndex(preds['t'])
                    truth=preds['y']*capacity
                    prediction=preds['p']*capacity
                baseline=d.P.loc[index].to_numpy()
                if baseline_data is None:
                    baseline_data=(index,truth)
                else:
                    assert baseline_data[0].equals(index) and np.array_equal(baseline_data[1],truth)
                for j in range(6):
                    target=truth[:,j]
                    forecast=prediction[:,j]
                    if label=='MSE':
                        records.append([capacity,(j+1)*10,'Persistence',len(index),*score(target,baseline),0,0,0,0])
                    records.append([capacity,(j+1)*10,label,len(index),*score(target,forecast),
                                    *paired_ci(index,target,forecast,baseline)])
        cols=['capacity_kw','horizon_min','model_or_gru_objective','n','rmse_kw','mae_kw',
              'delta_rmse_low_kw','delta_rmse_high_kw','delta_mae_low_kw','delta_mae_high_kw']
        results=pd.DataFrame(records,columns=cols)
        results.to_csv(args.output/'gru_loss_scores.csv',index=False)
        print(results[results.horizon_min==60].round(3).to_string(index=False))

if __name__=='__main__':
    main()
