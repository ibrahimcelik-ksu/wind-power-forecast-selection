"""Matched MAE-trained linear and LightGBM fits, paired with original GRU daily errors."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from lightgbm import LGBMRegressor
from threadpoolctl import threadpool_limits
D=Path(__file__).resolve().parent;B=D.parent;P=B.parent
sys.path[:0]=[str(B/'benchmark'),str(B/'multisite'),str(P/'validation/code')]
from folds import CAP,get_year,sample_balanced
from linear_control import lad
from benchmark import windows
def summarize(day,pred,y,cap):
 err=(pred-y)*cap
 return np.stack([np.column_stack([np.bincount(day,weights=abs(e)),np.bincount(day,weights=e*e)]) for e in err.T],axis=1)
def run(tag):
 out=D/'daily'/(tag+'.npz')
 if out.exists():return
 site,yr=tag.rsplit('_',1);yr=int(yr);local=site in ('A15','A25')
 if local:
  cap={'A15':1500,'A25':2500}[site];x,y,base,target,w,ix,_,(tr,va,te)=windows(pd.read_pickle(P/'validation/data'/f'{site}.pkl'),cap,yr-1)
  xx=x[:,:,:2].reshape(len(x),48);X,V,T=xx[tr],xx[va],xx[te]
  Y=y[tr];yv=target[va];yt=target[te];bv=base[va];bt=base[te];wb=w[va];wt=w[te];date=ix[te];gr=np.load(P/'validation/cache'/f'{site}_GRU-MAE.npz')['GRU-MAE'];choices=pd.read_csv(B/'field_final/decision.csv').query("unit==@site and rule=='band' and ref=='Persistence'").sort_values('lead')[['val_low','val_mid','val_high']].values.T<0
 else:
  cap=CAP[site];x,y,b,t,u=get_year(B/'run',site,yr-1);xt,yy,bb,t2,_=get_year(B/'run',site,yr)
  split=np.datetime64(f'{yr}-01-01')-np.timedelta64(28,'D');tr=sample_balanced(t+np.timedelta64(60,'m')<split,u,6144);va=sample_balanced(t>=split,u,1536)
  mu=x[tr].mean((0,1),dtype='float64');sd=x[tr].std((0,1),dtype='float64').clip(.000001)
  def scale(z):return ((z-mu)/sd).astype('f').reshape(len(z),48)
  X,V,T=scale(x[tr]),scale(x[va]),scale(xt);Y=y[tr];bv=b[va,None];bt=bb[:,None];yv=y[va]+bv;yt=yy+bt;wb=x[va,-1,1];wt=xt[:,-1,1];date=pd.DatetimeIndex(t2)
 day=(date.normalize()-pd.Timestamp(f'{yr}-01-01')).days.to_numpy();vb=np.digitize(wb,[5,11]);tb=np.digitize(wt,[5,11]);a={'n':np.bincount(day),'Persist':summarize(day,bt,yt,cap)}
 def record(name,pr,choose):
  for policy,z in [('always',pr),('fixed',np.where((tb==1)[:,None],pr,bt)),('local',np.where(choose[tb],pr,bt))]:a[name+'_'+policy]=summarize(day,z,yt,cap)
  a[name+'_choices']=choose
 if local:record('GRU',gr,choices)
 else:
  z=np.load(B/'multisite/daily'/(tag+'.npz'));assert np.array_equal(z['n'],a['n']);np.testing.assert_allclose(z['Persist'],a['Persist'],rtol=1e-6,atol=.01)
  for k,old in [('always','GRU'),('fixed','Fixed'),('local','Local'),('choices','choose')]:a['GRU_'+k]=z[old]
 with threadpool_limits(1):
  for name in ['Linear','LightGBM']:
   if name=='Linear':
    model=lad(X,Y);pv=np.clip(bv+model(V),0,1.05);pt=np.clip(bt+model(T),0,1.05)
   else:
    preds=[];vals=[]
    for j in range(6):
     model=LGBMRegressor(objective='regression_l1',n_estimators=100,num_leaves=15,learning_rate=.03,n_jobs=1,verbosity=-1,random_state=17).fit(X,Y[:,j])
     vals.append(model.predict(V));preds.append(model.predict(T))
    pv=np.clip(bv+np.stack(vals,1),0,1.05);pt=np.clip(bt+np.stack(preds,1),0,1.05)
   diff=abs(pv-yv)-abs(bv-yv);choose=np.array([diff[vb==k].mean(0)<0 if (vb==k).any() else diff.mean(0)<0 for k in range(3)])
   record(name,pt,choose)
 np.savez_compressed(out,**a);print(tag,len(day),flush=True)
if __name__=='__main__':
 (D/'daily').mkdir(exist_ok=True)
 with ProcessPoolExecutor(4) as pool:list(pool.map(run,['A15_2017','A25_2018']+[f'{s}_{y}' for s in CAP for y in range(2017,2027 if s=='HillofTowie' else 2025)]))
