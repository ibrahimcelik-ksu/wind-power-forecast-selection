"""Matched six-lead GRU and bidirectional LSTM weather ablation from the raw workbook."""
import argparse
import copy
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from transfer_study import read_turbine, HORIZONS
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

def initialize(kind, seed):
    rng=np.random.default_rng(seed)
    width=8 if kind=='GRU' else 6
    def block(gates):
        return [rng.normal(0,1/np.sqrt(width+4),(width+4,width*gates)),np.zeros(width*gates)]
    if kind=='GRU':
        params=block(2)+block(1);encoded=width
    else:
        params=block(4)+block(4);params[1][width:2*width]=1;params[3][width:2*width]=1;encoded=width*2
    return [a.astype(np.float32) for a in params+[rng.normal(0,.02,(encoded,6)),np.zeros(6)]]

def lstm(x,w,b):
    h=np.zeros((len(x),w.shape[1]//4),dtype=x.dtype); c=np.zeros_like(h); hist=[]
    for xt in x.transpose(1,0,2):
        combined=np.c_[xt,h];g=combined@w+b
        i,f,o,z=np.split(g,4,axis=1);i,f,o,z=expit(i),expit(f),expit(o),np.tanh(z)
        c0=c;c=f*c+i*z;ct=np.tanh(c);h=o*ct
        hist.append((combined,i,f,o,z,c0,ct))
    return h,hist

def lstm_back(hist,w,dh):
    dw=np.zeros_like(w);db=np.zeros(w.shape[1],dtype=w.dtype);dc=np.zeros_like(dh)
    for joined,i,f,o,z,c0,ct in reversed(hist):
        dc+=dh*o*(1-ct**2)
        dg=np.c_[dc*z*i*(1-i),dc*c0*f*(1-f),dh*ct*o*(1-o),dc*i*(1-z*z)]
        dw+=joined.T@dg;db+=dg.sum(0);dh=(dg@w.T)[:,4:];dc=dc*f
    return [dw,db]

def gru(x,w,b,wc,bc):
    h=np.zeros((len(x),len(b)//2),dtype=x.dtype);history=[]
    for xt in x.transpose(1,0,2):
        joined=np.c_[xt,h];z,r=np.split(expit(joined@w+b),2,axis=1)
        candidate_in=np.c_[xt,r*h];n=np.tanh(candidate_in@wc+bc)
        history.append((joined,candidate_in,z,r,n,h));h=z*h+(1-z)*n
    return h,history

def gru_back(history,w,wc,dh):
    dw=np.zeros_like(w);dbc=np.zeros(wc.shape[1],dtype=w.dtype);db=np.zeros(w.shape[1],dtype=w.dtype);dwc=np.zeros_like(wc)
    for joined,candidate_in,z,r,n,h in reversed(history):
        dn=dh*(1-z)*(1-n*n);dz=dh*(h-n)*z*(1-z);drh=(dn@wc.T)[:,4:]
        dg=np.c_[dz,drh*h*r*(1-r)];dw+=joined.T@dg;db+=dg.sum(0)
        dwc+=candidate_in.T@dn;dbc+=dn.sum(0);dh=dh*z+drh*r+(dg@w.T)[:,4:]
    return [dw,db,dwc,dbc]

def forward(x,params,kind):
    if kind=='GRU':
        h,history=gru(x,*params[:4]);cache=history
    else:
        a,ca=lstm(x,*params[:2]);b,cb=lstm(x[:,::-1],*params[2:4]);h=np.c_[a,b];cache=(ca,cb)
    return h@params[4]+params[5],(h,cache)

def gradients(x,y,params,kind):
    out,(h,cache)=forward(x,params,kind);dif=out-y;dy=2*dif/dif.size;dh=dy@params[4].T
    if kind=='GRU':
        grad=gru_back(cache,params[0],params[2],dh)
    else:
        left,right=np.split(dh,2,axis=1)
        grad=lstm_back(cache[0],params[0],left)+lstm_back(cache[1],params[2],right)
    return [*grad,h.T@dy,dy.sum(0)]

def check_gradient(kind):
    rng=np.random.default_rng(29);x=rng.normal(size=(3,5,4));y=rng.normal(size=(3,6))
    params=[q.astype(float) for q in initialize(kind,41)];grads=gradients(x,y,params,kind)
    for par,g in zip(params,grads):
        j=np.unravel_index(np.argmax(abs(g)),g.shape);original=par[j];eps=1e-5
        par[j]=original+eps;hi=np.mean((forward(x,params,kind)[0]-y)**2)
        par[j]=original-eps;lo=np.mean((forward(x,params,kind)[0]-y)**2);par[j]=original
        assert np.isclose((hi-lo)/(2*eps),g[j],atol=1e-7,rtol=1e-4)

def predict(x,params,kind):
    return np.vstack([forward(x[i:i+512],params,kind)[0] for i in range(0,len(x),512)])

def train(x,y,xv,yv,kind,seed):
    params=initialize(kind,seed);m=[np.zeros_like(q) for q in params];v=copy.deepcopy(m)
    best=np.inf;step=0;rng=np.random.default_rng(43)
    for epoch in range(1,11):
        batches=rng.permutation(len(x))
        for i in range(0,len(x),192):
            idx=batches[i:i+192];grad=gradients(x[idx],y[idx],params,kind);step+=1
            for j,g in enumerate(grad):
                m[j]=.9*m[j]+.1*g;v[j]=.999*v[j]+.001*g*g
                params[j]-=.002*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
        val=((predict(xv,params,kind)-yv)**2).mean()
        if val<best:
            best=val;checkpoint=copy.deepcopy(params);best_epoch=epoch
    return checkpoint,best_epoch

def run(job):
    year,kind,mode,cache,outdir=job;cap=1500 if year==2016 else 2500
    d=pd.read_pickle(cache).loc[f'{year}-04-17':f'{year+1}-03-31'].copy()
    P=d.P.to_numpy()/cap;V=d.W.to_numpy();tp=d.temp.mask(d.temp.eq(0)).ffill(limit=6)
    pr=d.press.mask(d.press.round(1).eq(904)|~d.press.between(850,930)).ffill(limit=6)
    rho=100*pr/(287.05*(273.15+tp))
    X=np.column_stack([P,V,tp if mode=='Raw T,p' else rho if mode=='Density' else np.zeros(len(d)),
                       pr if mode=='Raw T,p' else np.zeros(len(d))])
    idx=np.arange(23,len(d)-6);lag=idx[:,None]+np.arange(-23,1);future=idx[:,None]+HORIZONS
    good=np.isfinite(P[lag]).all(1)&np.isfinite(V[lag]).all(1)&np.isfinite(P[future]).all(1)
    idx,lag,future=idx[good],lag[good],future[good];t=d.index
    tr=np.flatnonzero(t[future[:,-1]]<pd.Timestamp(f'{year}-12-01'))[::3]
    va=(t[idx]>=pd.Timestamp(f'{year}-12-01'))&(t[future[:,-1]]<pd.Timestamp(f'{year+1}-01-01'))
    te=t[idx]>=pd.Timestamp(f'{year+1}-01-01')
    mu=np.nanmean(X[lag[tr]].reshape(-1,4),axis=0);sd=np.nanstd(X[lag[tr]].reshape(-1,4),axis=0)
    X=np.nan_to_num((X-mu)/np.where(sd>1e-8,sd,1)).astype('f');windows=X[lag];y=(P[future]-P[idx,None]).astype('f')
    b=P[idx[te],None];truth=P[future[te]];wind=V[idx[te]];preds=[];epochs=[]
    with threadpool_limits(limits=1):
        for seed in [17,41,73]:
            ck,e=train(windows[tr],y[tr],windows[va],y[va],kind,seed)
            preds.append(np.clip(b+predict(windows[te],ck,kind),0,1.05));epochs.append(e)
    pred=np.mean(preds,axis=0);rows=[]
    tag=mode.replace(',','').replace(' ','_')
    # Transient predictions permit paired comparisons; raw records are not distributed.
    np.savez_compressed(outdir/f'{year}_{kind}_{tag}.npz',t=t[idx[te]].to_numpy(),y=truth,p=pred)
    for j,h in enumerate(HORIZONS):
        for band,mask in [('all',np.ones(len(b),bool)),('<5',wind<5),('5-11',(wind>=5)&(wind<11)),('>=11',wind>=11)]:
            err=(pred-truth)[mask,j];rmse=np.sqrt(np.mean(err*err));base=np.sqrt(np.mean(((b-truth)[mask,j])**2))
            rows.append([cap,kind,mode,h*10,band,len(tr),int(va.sum()),int(mask.sum()),*epochs,
                         100*rmse,100*base,rmse*cap,np.mean(abs(err))*cap,100*(1-rmse/base)])
    print(year,kind,mode,epochs,flush=True)
    return pd.DataFrame(rows,columns=['capacity_kw','architecture','input','horizon_min','wind_bin_ms','n_train','n_valid','n_test',
                         'epoch_17','epoch_41','epoch_73','nrmse_pct','pers_nrmse_pct','rmse_kw','mae_kw','skill_pct'])

def main():
    from transfer_study import paired_interval
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('workbook',type=Path);ap.add_argument('outdir',type=Path)
    ap.add_argument('--jobs',type=int,default=3);args=ap.parse_args()
    args.outdir.mkdir(exist_ok=True,parents=True)
    for k in ('GRU','BiLSTM'):check_gradient(k)
    d=read_turbine(args.workbook)
    met=pd.read_excel(args.workbook,usecols=['TIME','Amb AirTemp Outside (avg )','Amb AirPress (avg )'])
    met=met.rename(columns={'TIME':'time','Amb AirTemp Outside (avg )':'temp','Amb AirPress (avg )':'press'}).set_index('time')
    if not isinstance(met.index,pd.DatetimeIndex):met.index=pd.to_datetime(met.index,unit='D',origin='1899-12-30').round('min')
    cache=args.outdir/'rnn_input.pkl';d.join(met.apply(pd.to_numeric,errors='coerce')).to_pickle(cache)
    try:
        jobs=[(y,k,m,cache,args.outdir) for y in (2016,2017) for k in ('GRU','BiLSTM') for m in ('Base','Raw T,p','Density')]
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:res=list(ex.map(run,jobs))
        pd.concat(res).to_csv(args.outdir/'recurrent_scores.csv',index=False)
        intervals=[]
        for y in (2016,2017):
            for k in ('GRU','BiLSTM'):
                paths=[args.outdir/f'{y}_{k}_{m}.npz' for m in ('Base','Raw_Tp','Density')]
                with np.load(paths[0]) as ref:
                    for name,path in zip(['Raw T,p','Density'],paths[1:]):
                        with np.load(path) as alt:
                            assert np.array_equal(alt['t'],ref['t']) and np.array_equal(alt['y'],ref['y'])
                            for j,h in enumerate(HORIZONS):
                                lo,hi=paired_interval(pd.DatetimeIndex(alt['t']),alt['p'][:,j],ref['p'][:,j],alt['y'][:,j])
                                score=lambda a: np.sqrt(np.mean((a['p'][:,j]-a['y'][:,j])**2))
                                intervals.append([y,k,name,h*10,100*(score(alt)-score(ref)),lo,hi])
                for path in paths:path.unlink()
        pd.DataFrame(intervals,columns=['start_year','architecture','input','horizon_min','delta_nrmse_pp','ci_low_pp','ci_high_pp']).to_csv(args.outdir/'recurrent_intervals.csv',index=False)
    finally:cache.unlink(missing_ok=True)
if __name__=='__main__':main()
