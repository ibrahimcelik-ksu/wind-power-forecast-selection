"""Forecast transfer after turbine replacement. Run with --help for inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

HORIZONS = np.arange(1, 7)
LEADS = (0, 1, 2, 3, 6, 12, 23)
FEATURES = ["P", "W", "Wmax", "WD"]
RATING = 2500.
OLD_END = pd.Timestamp("2017-04-04")
NEW_START = pd.Timestamp("2017-04-17")
CASES = {str(m): (NEW_START, m.start_time, m.start_time, (m+1).start_time)
         for m in pd.period_range("2017-10", "2018-03", freq="M")}
for days in (7, 14, 30):
    CASES[f"initial_{days:02d}d"] = (NEW_START, NEW_START+pd.Timedelta(days=days),
                                     NEW_START+pd.Timedelta(days=30), NEW_START+pd.Timedelta(days=44))

def read_turbine(path):
    d = pd.read_excel(path, usecols=["TIME","ActivePower (avg )","Wind speed(avg )","Wind speed (max )","Wind Dir (avg )"])
    d = d.rename(columns={"TIME":"time","ActivePower (avg )":"P","Wind speed(avg )":"W",
                         "Wind speed (max )":"Wmax","Wind Dir (avg )":"WD"}).set_index("time").sort_index()
    if not isinstance(d.index,pd.DatetimeIndex):
        d.index = pd.to_datetime(d.index,unit="D",origin="1899-12-30").round("min")
    if not d.index.is_unique:
        raise ValueError("Duplicate timestamps")
    return d.apply(pd.to_numeric,errors="coerce").asfreq("10min")

def examples(d, factor):
    """Construct history and six future labels. Power is expressed per new-turbine rating."""
    power = d.P * factor / RATING
    speed = d.W
    data = {}
    for lag in LEADS:
        data[f"power_{lag}"] = power.shift(lag)
        data[f"wind_{lag}"] = speed.shift(lag)
    for name, x in [("power",power),("wind",speed)]:
        data[f"{name}_mean_24"] = x.rolling(24).mean()
        data[f"{name}_sd_24"] = x.rolling(24).std()
    data["wind_max"] = d.Wmax
    wd = np.deg2rad(d.WD)
    data["direction_sin"],data["direction_cos"] = np.sin(wd),np.cos(wd)
    hour = (d.index.hour+d.index.minute/60)*np.pi/12
    data["hour_sin"],data["hour_cos"] = np.sin(hour),np.cos(hour)
    x = pd.DataFrame(data,index=d.index)
    y = np.column_stack([(power.shift(-int(h))-power).to_numpy() for h in HORIZONS])
    ok = np.isfinite(x).all(axis=1).to_numpy() & np.isfinite(y).all(axis=1)
    return x.to_numpy(dtype=np.float32), y.astype(np.float32), ok

def median_bins(d):
    q=d.loc[d.P.notna() & d.W.notna()].copy()
    return q.groupby(np.floor(q.W)).P.agg(["median","size"])

def paired_interval(ix, pred, ref, y):
    """Paired circular seven-day block resampling within a single test interval."""
    c=pd.DataFrame({"s":(pred-y)**2,"r":(ref-y)**2,"n":1},index=ix).resample("D").sum()
    n=len(c);rng=np.random.default_rng(2026)
    starts=rng.integers(0,n,(2000,int(np.ceil(n/7))))
    ids=((starts[:,:,None]+np.arange(7))%n).reshape(2000,-1)[:,:n]
    total=c.to_numpy()[ids].sum(axis=1)
    dif=100*(np.sqrt(total[:,0]/total[:,2])-np.sqrt(total[:,1]/total[:,2]))
    return np.quantile(dif,[.025,.975])

def run_case(job):
    name, cache, output = job
    d=pd.read_pickle(cache)
    train_start, train_end, test_start, test_end = CASES[name]
    old=d.loc[d.index<OLD_END]
    new=d.loc[d.index>=NEW_START]
    old_scaled, old_y_scaled, old_ok=examples(old,2500/1500)
    old_raw, old_y_raw, _=examples(old,1)
    x,y,ok=examples(new,1)
    lead=pd.Timedelta(hours=1)
    tr=ok & (new.index>=train_start) & (new.index+lead<train_end)
    te=ok & (new.index>=test_start) & (new.index+lead<test_end)
    target_obs=new[(new.index>=train_start)&(new.index<train_end)]
    eligible=median_bins(old).join(median_bins(target_obs),lsuffix="_old",rsuffix="_new",how="inner")
    similar=eligible[(eligible.size_old>=30)&(eligible.size_new>=30)
                     & ((eligible.median_old-eligible.median_new).abs()<=125)].index
    index=new.index[te]
    actual=y[te].astype(float)+x[te,0,None]
    persisted=np.broadcast_to(x[te,0,None],actual.shape)
    forecasts={"Persistence":persisted}
    counts={}
    variants=[("Target only",None,None,None),
              ("Scaled all",old_scaled,old_y_scaled,old_ok),
              ("Scaled high wind",old_scaled,old_y_scaled,old_ok&(old.W.to_numpy()>=12)),
              ("Similar bins",old_raw,old_y_raw,old_ok & np.isin(np.floor(old.W.to_numpy()),similar))]
    with threadpool_limits(limits=1):
        for label,source_x,source_y,keep in variants:
            tx,ty=x[tr],y[tr]
            weights=np.ones(len(tx))
            n_old=0 if keep is None else int(keep.sum())
            counts[label]=n_old
            if n_old:
                tx=np.concatenate([tx,source_x[keep]])
                ty=np.concatenate([ty,source_y[keep]])
                weights=np.r_[weights,np.full(n_old,min(1,int(tr.sum())/n_old))]
            ph=[]
            for j in range(len(HORIZONS)):
                model=HistGradientBoostingRegressor(max_iter=65,learning_rate=.065,max_leaf_nodes=15,
                    min_samples_leaf=40,l2_regularization=1,max_bins=63,early_stopping=False,random_state=41)
                model.fit(tx,ty[:,j],sample_weight=weights)
                ph.append(np.clip(x[te,0]+model.predict(x[te]),0,1.05))
            forecasts[label]=np.column_stack(ph)
    data=[]
    regime=new.W.to_numpy()[te]
    for label,pr in forecasts.items():
        for j,h in enumerate(HORIZONS):
            low,high=paired_interval(index,pr[:,j],forecasts["Target only"][:,j],actual[:,j])
            for band,mask in [("all",np.ones(len(index),dtype=bool)),("<5",regime<5),
                              ("5-11",(regime>=5)&(regime<11)),(">=11",regime>=11),(">=12",regime>=12)]:
                if not mask.any():continue
                error=(pr-actual)[mask,j]
                rmse=np.sqrt(np.mean(error**2))
                base=np.sqrt(np.mean((persisted-actual)[mask,j]**2))
                target=np.sqrt(np.mean((forecasts["Target only"]-actual)[mask,j]**2))
                data.append([name,label,int(h)*10,band,int(mask.sum()),100*rmse,RATING*rmse,
                    RATING*np.mean(np.abs(error)),100*(1-rmse/base) if base else np.nan,
                    100*(rmse-target),low if band=="all" else np.nan,high if band=="all" else np.nan])
    columns=["case","method","horizon_min","wind_bin_ms","test_origins","nrmse_pct",
             "rmse_kw","mae_kw","skill_vs_persistence_pct","delta_nrmse_vs_target_pp","ci_low_pp","ci_high_pp"]
    pd.DataFrame(data,columns=columns).to_csv(output/f"scores_{name}.csv",index=False)
    info={"case":name,"train_origins":int(tr.sum()),"test_origins":int(te.sum()),
          "train_wind_gt12":int((new.W.to_numpy()[tr]>12).sum()),"test_wind_gt12":int((regime>12).sum()),
          "similar_bins_left_edges_ms":",".join(str(int(i)) for i in similar)}
    info.update({s+"_source_n":v for s,v in counts.items()})
    print(name,info["train_origins"],info["test_origins"],flush=True)
    return info

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("workbook",type=Path)
    ap.add_argument("outdir",type=Path)
    ap.add_argument("--jobs",type=int,default=2)
    args=ap.parse_args()
    args.outdir.mkdir(parents=True,exist_ok=True)
    cache=args.outdir/"input_cache.pkl"
    read_turbine(args.workbook).to_pickle(cache)
    try:
        jobs=[(key,cache,args.outdir) for key in CASES]
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            meta=list(ex.map(run_case,jobs))
        pd.DataFrame(meta).to_csv(args.outdir/"sample_counts.csv",index=False)
        parts=[args.outdir/f"scores_{key}.csv" for key in CASES]
        pd.concat([pd.read_csv(p) for p in parts],ignore_index=True).to_csv(args.outdir/"transfer_scores.csv",index=False)
        for p in parts:p.unlink()
    finally:
        cache.unlink(missing_ok=True)
if __name__=="__main__":main()
