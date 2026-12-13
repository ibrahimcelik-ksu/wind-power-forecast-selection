"""Matched GRU and linear baselines with strictly chronological evaluation."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from gru_losses import train,predict,check_gradient

def windows(df,cap,year):
    power=df.P.to_numpy()/cap;w=df.W.to_numpy();origin=np.arange(23,len(df)-6)
    lag=origin[:,None]+np.arange(-23,1);future=origin[:,None]+np.arange(1,7)
    valid=np.isfinite(power[lag]).all(1)&np.isfinite(w[lag]).all(1)&np.isfinite(power[future]).all(1)
    origin,lag,future=origin[valid],lag[valid],future[valid];t=df.index
    tr=np.flatnonzero(t[future[:,-1]]<pd.Timestamp(f'{year}-12-01'))[::3]
    va=(t[origin]>=pd.Timestamp(f'{year}-12-01'))&(t[future[:,-1]]<pd.Timestamp(f'{year+1}-01-01'))
    te=t[origin]>=pd.Timestamp(f'{year+1}-01-01')
    fields=np.column_stack((power,w,np.zeros((len(df),2))))
    mu=fields[lag[tr]].reshape(-1,4).mean(0);sd=fields[lag[tr]].reshape(-1,4).std(0)
    x=((fields-mu)/np.where(sd>1e-8,sd,1)).astype('f')[lag]
    target=power[future];y=(target-power[origin,None]).astype('f')
    return x,y,power[origin,None],target,w[origin],t[origin],future,(tr,va,te)

def lad(x,y):
    eps=.0005;penalty=.01
    x=np.column_stack((np.ones(len(x)),x)).astype(float);target=y.astype(float)
    shape=(x.shape[1],y.shape[1])
    def fn(coef):
        b=coef.reshape(shape);err=x@b-target;radius=np.sqrt(err**2+eps**2)
        obj=(radius-eps).sum()/len(x)+penalty/2*(b[1:]**2).sum()
        g=x.T@(err/radius)/len(x);g[1:]+=penalty*b[1:]
        return obj,g.ravel()
    fit=minimize(fn,np.zeros(np.prod(shape)),jac=True,method='L-BFGS-B',options={'maxiter':1200,'ftol':1e-10,'gtol':1e-6,'maxcor':15})
    if not fit.success:raise RuntimeError(fit.message)
    b=fit.x.reshape(shape)
    return lambda xx:xx@b[1:]+b[0]

def adjust(vp,tp,vb,tb,vy,vw,tw,by_band):
    weights=np.linspace(0,1,11)
    vband=np.digitize(vw,[5,11]) if by_band else np.zeros(len(vw),int)
    tband=np.digitize(tw,[5,11]) if by_band else np.zeros(len(tw),int)
    losses=abs(vb[:,None,:]+weights[None,:,None]*(vp-vb)[:,None,:]-vy[:,None,:])
    glob=losses.mean(0).argmin(0);result=tp.copy()
    for k in np.unique(tband):
        use=vband==k;apply=tband==k
        selected=losses[use].mean(0).argmin(0) if use.any() else glob
        result[apply]=tb[apply]+weights[selected]*(tp[apply]-tb[apply])
    return result

def run(job):
    root,unit,method=job;cap={'A15':1500,'A25':2500}.get(unit,2050)
    year=2016 if unit=='A15' else 2017
    d=pd.read_pickle(root/'data'/f'{unit}.pkl')
    x,y,b,truth,w,ix,fu,(tr,va,te)=windows(d,cap,year)
    clip=lambda a:np.clip(a,0,1.05)
    with threadpool_limits(limits=1):
        if method.startswith('GRU'):
            loss=method.split('-')[1];preds=[]
            for seed in (17,41,73):
                ck,_=train(x[tr],y[tr],x[va],y[va],'GRU',seed,loss)
                preds.append(clip(b[te]+predict(x[te],ck,'GRU')))
            result={method:np.mean(preds,axis=0)}
        else:
            xx=x[:,:,:2].reshape(len(x),-1).astype(float)
            if method=='Ridge':
                best=np.inf
                for penalty in (.1,1,10,100,1000):
                    m=Ridge(alpha=penalty).fit(xx[tr],y[tr])
                    error=np.mean((clip(b[va]+m.predict(xx[va]))-truth[va])**2)
                    if error<best:predict_linear=m.predict;best=error
            else:predict_linear=lad(xx[tr],y[tr])
            vp=clip(b[va]+predict_linear(xx[va]));tp=clip(b[te]+predict_linear(xx[te]))
            result={method:tp}
            for label,by_band in [('global',False),('band',True)]:
                result[method+'-'+label]=adjust(vp,tp,b[va],b[te],truth[va],w[va],w[te],by_band)
    cache=root/'cache';cache.mkdir(exist_ok=True)
    np.savez_compressed(cache/f'{unit}_{method}.npz',**result)
    if method=='Ridge':
        stop=d.stop.to_numpy()[fu[te]] if 'stop' in d else np.zeros_like(truth[te],bool)
        np.savez_compressed(cache/f'{unit}_target.npz',truth=truth[te],base=b[te],wind=w[te],index=ix[te].to_numpy(),cap=cap,stop=stop,counts=[len(tr),va.sum(),te.sum()])
    print(unit,method,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--units',nargs='+',default=['T11','T12','T13','T14','T15'])
    a=p.parse_args()
    for name in ['MSE','MAE']:check_gradient('GRU',name)
    jobs=[(a.root,unit,m) for unit in a.units for m in ['GRU-MSE','GRU-MAE','Ridge','LAD']]
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:list(pool.map(run,jobs))
