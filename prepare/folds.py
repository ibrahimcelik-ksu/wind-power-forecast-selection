"""Create issue-time matched, turbine-stratified folds on a regular UTC grid."""
from pathlib import Path
import re
import numpy as np
import pandas as pd

CAP={'Penmanshiel':2050.,'Kelmarsh':2050.,'HillofTowie':2300.}

def get_year(root,site,year):
    folder=root/'reduced'/site
    by_unit={}
    for path in sorted(folder.glob(f'T*_{year}*.pkl')):
        if site=='Penmanshiel' and year==2023 and path.stem.count('_')==1:continue
        by_unit.setdefault(path.stem.split('_')[0],[]).append(path)
    output=[]
    for unit,paths in by_unit.items():
        data=pd.concat([pd.read_pickle(p).dropna(how='all') for p in paths]).sort_index()
        data=data[data.index==data.index.floor('10min')]
        if not data.index.is_unique:
            group=data.groupby(level=0,sort=False)
            variants=group.nunique()
            data=group.first().mask(variants>1)
        data=data.loc[f'{year}-01-01':f'{year}-12-31'].asfreq('10min')
        if len(data)<30:continue
        power=data.P.to_numpy('float32')/CAP[site];wind=data.W.to_numpy('float32')
        dates=data.index
        tick=np.array((dates.hour*6+dates.minute//10),dtype=int)
        issue=np.flatnonzero(tick%12==(dates.dayofyear.to_numpy()-1)%12)
        issue=issue[(issue>=23)&(issue+6<len(data))]
        lag=issue[:,None]+np.arange(-23,1);future=issue[:,None]+np.arange(1,7)
        ok=np.isfinite(power[lag]).all(1)&np.isfinite(wind[lag]).all(1)&np.isfinite(power[future]).all(1)
        issue,lag,future=issue[ok],lag[ok],future[ok]
        if not len(issue):continue
        x=np.stack((power[lag],wind[lag]),axis=-1)
        output.append((x,power[future]-power[issue,None],power[issue],dates.values[issue],np.full(len(issue),int(unit[1:]),dtype='int16')))
    if not output:raise RuntimeError(f'No eligible measurements for {site} {year}')
    return [np.concatenate(v) for v in zip(*output)]

def sample_balanced(mask,ids,cap):
    rng=np.random.default_rng(20261202)
    selected=[]
    for unit in np.unique(ids[mask]):
        candidates=np.flatnonzero(mask&(ids==unit))
        selected.extend(rng.choice(candidates,min(len(candidates),cap//len(np.unique(ids[mask]))),replace=False))
    return np.sort(selected)

def build(root,site,year):
    x,y,base,times,unit=get_year(root,site,year-1)
    split=np.datetime64(f'{year}-01-01')-np.timedelta64(28,'D')
    train=sample_balanced(times+np.timedelta64(60,'m')<split,unit,6144)
    valid=sample_balanced(times>=split,unit,1536)
    assert len(train)>100 and len(valid)>50
    xt,yt,bt,tt,ut=get_year(root,site,year)
    mu=x[train].mean((0,1),dtype='float64').astype('float32')
    sd=x[train].std((0,1),dtype='float64').astype('float32').clip(.000001)
    return ((x[train]-mu)/sd,y[train],(x[valid]-mu)/sd,y[valid],(xt-mu)/sd,yt,bt,pd.DatetimeIndex(tt),ut)
