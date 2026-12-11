"""Fit and score one site-specific Transformer ensemble on the archived forecast origins."""
from pathlib import Path
import sys,argparse,ast
import numpy as np,pandas as pd
from sklearn.isotonic import IsotonicRegression
from encoder import train,predict
D=Path(__file__).resolve().parent
B=D.parent/'access_revision'
sys.path.insert(0,str(B/'benchmark'))
from folds import get_year,sample_balanced,CAP

def fit(site,year):
    quarter=year==2016
    scope=dict(np=np,pd=pd,IsotonicRegression=IsotonicRegression)
    func=next(n for n in ast.parse((B/'curve_test/experiment.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='operating_bands')
    exec(compile(ast.Module(body=[func],type_ignores=[]),'curve','exec'),scope)
    x,y,b,t,u=get_year(B/'run',site,year if quarter else year-1)
    cutoff=np.datetime64('2016-09-01') if quarter else np.datetime64(f'{year}-01-01')-np.timedelta64(28,'D')
    past=t+np.timedelta64(60,'m')<cutoff;valid=t>=cutoff
    if quarter:valid &= t+np.timedelta64(60,'m')<np.datetime64('2016-10-01')
    tr=sample_balanced(past,u,6144);va=sample_balanced(valid,u,1536)
    if quarter:
        test=t>=np.datetime64('2016-10-01');xt,yt,bt,tt,ut=[a[test] for a in [x,y,b,t,u]]
    else:xt,yt,bt,tt,ut=get_year(B/'run',site,year)
    day=(pd.DatetimeIndex(tt).normalize()-pd.Timestamp('2016-10-01' if quarter else f'{year}-01-01')).days.to_numpy()
    n=np.bincount(day);ref=np.load(B/'frequency'/('q4' if quarter else 'daily')/f'{site}_{year}.npz')
    np.testing.assert_array_equal(n,ref['n'])
    wt=xt[:,-1,1];masks={'fixed':(wt>=5)&(wt<11)}
    bounds={}
    for uid in np.unique(ut):
        sel=(u==uid)&past;bounds[uid]=scope['operating_bands'](x[sel,-1,1],b[sel])
    for key in ['c0595','c1090','c2080']:
        mask=np.zeros(len(wt),bool)
        for uid,r in bounds.items():
            lo,hi=r.get(key,(np.nan,np.nan))
            if not np.isfinite(lo+hi) or hi<=lo:lo,hi=5,11
            mask|=(ut==uid)&(wt>=lo)&(wt<hi)
        masks[key]=mask
    k=np.bincount(day,weights=masks['c1090'],minlength=len(n));np.testing.assert_array_equal(k,ref['active'])
    mu=x[tr].mean((0,1),dtype='float64');sd=x[tr].std((0,1),dtype='float64').clip(1e-6)
    X,V,T=[((z-mu)/sd).astype('f') for z in (x[tr],x[va],xt)]
    preds=[];epochs=[]
    for seed in [17,41,73]:
        params,epoch=train(X,y[tr],V,y[va],seed);epochs.append(epoch)
        preds.append(np.clip(bt[:,None]+predict(params,T),0,1.05))
    ap=np.abs(yt)*CAP[site];am=np.abs(np.mean(preds,0)-(bt[:,None]+yt))*CAP[site];dif=am-ap
    def sums(a):return np.stack([np.bincount(day,weights=v,minlength=len(n)) for v in a.T],axis=1)
    data=dict(n=n,k=k,epochs=epochs,persist=sums(ap),model=sums(am))
    for key,mask in masks.items():data[key]=sums(ap+mask[:,None]*dif)
    if quarter:
        _,inv=np.unique(np.stack([ut,day],axis=1),axis=0,return_inverse=True)
        rate=(np.bincount(inv,weights=masks['c1090'])/np.bincount(inv))[inv]
    else:rate=k[day]/n[day]
    data['equal']=sums(ap+rate[:,None]*dif)
    if not quarter:
        old=np.load(B/'curve_test/daily'/f'{site}_{year}.npz')
        np.testing.assert_allclose(data['persist'],old['Persist'][:,:,0],rtol=3e-6,atol=.12)
    folder=D/'daily';folder.mkdir(exist_ok=True)
    tmp=folder/f'{site}_{year}.tmp';final=folder/f'{site}_{year}.npz'
    with tmp.open('wb') as f:np.savez_compressed(f,**data)
    tmp.replace(final)
    print(site,year,n.sum(),epochs,flush=True)
if __name__=='__main__':fit(sys.argv[1],int(sys.argv[2]))
