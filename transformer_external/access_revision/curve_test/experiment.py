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
from gru_losses import train,predict
from sklearn.isotonic import IsotonicRegression
from benchmark import windows
def summarize(day,pred,y,cap):
 err=(pred-y)*cap
 return np.stack([np.column_stack([np.bincount(day,weights=abs(e)),np.bincount(day,weights=e*e)]) for e in err.T],axis=1)
def operating_bands(wind,power):
 # One half-metre bin per row; sparse bins do not determine a crossing.
 bins=np.arange(0,25.5,.5)
 ids=np.digitize(wind,bins)-1
 keep=(ids>=0)&(ids<len(bins)-1)&np.isfinite(power)
 d=pd.DataFrame({'id':ids[keep],'power':power[keep]})
 v=d.groupby('id').power.agg(['size','median']);v=v[v['size']>=10]
 if len(v)<2:return {}
 centers=(v.index.to_numpy()+.5)*.5
 q=IsotonicRegression(increasing=True).fit_transform(centers,v['median'],sample_weight=v['size'])
 def crossing(level):
  ix=np.flatnonzero(q>=level)
  if not len(ix) or ix[0]==0:return np.nan
  k=ix[0]
  return centers[k-1]+(level-q[k-1])*(centers[k]-centers[k-1])/(q[k]-q[k-1])
 return {key:(crossing(lo),crossing(hi)) for key,lo,hi in [('c1090',.1,.9),('c0595',.05,.95),('c2080',.2,.8)]}
def run(tag):
 out=D/'daily'/(tag+'.npz')
 if out.exists():return
 dest=D/'daily';site,yr=tag.rsplit('_',1);yr=int(yr);local=site in ('A15','A25')
 if local:
  cap={'A15':1500,'A25':2500}[site];x,y,base,target,w,ix,_,(tr,va,te)=windows(pd.read_pickle(P/'validation/data'/f'{site}.pkl'),cap,yr-1)
  source=pd.read_pickle(P/'validation/data'/f'{site}.pkl');cal=source.loc[source.index<pd.Timestamp(f'{yr-1}-12-01')].dropna(subset=['P','W'])
  curves={0:operating_bands(cal.W.to_numpy(),cal.P.to_numpy()/cap)};test_ids=np.zeros(te.sum(),int)
  xx=x[:,:,:2].reshape(len(x),48);X,V,T=xx[tr],xx[va],xx[te]
  Y=y[tr];yv=target[va];yt=target[te];bv=base[va];bt=base[te];wb=w[va];wt=w[te];date=ix[te];gr=np.load(P/'validation/cache'/f'{site}_GRU-MAE.npz')['GRU-MAE'];choices=pd.read_csv(B/'field_final/decision.csv').query("unit==@site and rule=='band' and ref=='Persistence'").sort_values('lead')[['val_low','val_mid','val_high']].values.T<0
 else:
  cap=CAP[site];x,y,b,t,u=get_year(B/'run',site,yr-1);xt,yy,bb,t2,test_ids=get_year(B/'run',site,yr)
  split=np.datetime64(f'{yr}-01-01')-np.timedelta64(28,'D');tr=sample_balanced(t+np.timedelta64(60,'m')<split,u,6144);va=sample_balanced(t>=split,u,1536)
  eligible=t+np.timedelta64(60,'m')<split
  curves={k:operating_bands(x[eligible&(u==k),-1,1],b[eligible&(u==k)]) for k in np.unique(u)}
  mu=x[tr].mean((0,1),dtype='float64');sd=x[tr].std((0,1),dtype='float64').clip(.000001)
  def scale(z):return ((z-mu)/sd).astype('f').reshape(len(z),48)
  X,V,T=scale(x[tr]),scale(x[va]),scale(xt);Y=y[tr];bv=b[va,None];bt=bb[:,None];yv=y[va]+bv;yt=yy+bt;wb=x[va,-1,1];wt=xt[:,-1,1];date=pd.DatetimeIndex(t2)
 day=(date.normalize()-pd.Timestamp(f'{yr}-01-01')).days.to_numpy();vb=np.digitize(wb,[5,11]);tb=np.digitize(wt,[5,11]);a={'n':np.bincount(day),'Persist':summarize(day,bt,yt,cap)}
 masks={};limits=[]
 for key in ['c1090','c0595','c2080']:
  use=np.zeros(len(wt),bool)
  for uid in np.unique(test_ids):
   lo,hi=curves.get(uid,{}).get(key,(np.nan,np.nan))
   fallback=not (np.isfinite(lo) and np.isfinite(hi) and lo<hi)
   if fallback:lo,hi=5.,11.
   which=test_ids==uid
   use[which]=(wt[which]>=lo)&(wt[which]<hi)
   limits.append([uid,yr,key,lo,hi,int(fallback),which.sum(),use[which].sum()])
  masks[key]=use
 pd.DataFrame(limits,columns='unit year rule lower upper fallback origins active'.split()).to_csv(dest/(tag+'_thresholds.csv'),index=False)
 def record(name,pr):
  for policy,m in dict(always=np.ones(len(wt),bool),fixed=(tb==1),**masks).items():
   a[name+'_'+policy]=summarize(day,np.where(m[:,None],pr,bt),yt,cap)
 if not local:
  def pad(v):return np.pad(v.reshape(len(v),24,2),((0,0),(0,0),(0,2)))
  preds=[]
  for seed in (17,41,73):
   ck,_=train(pad(X),Y,pad(V),y[va],'GRU',seed,'MAE')
   preds.append(np.clip(bt+predict(pad(T),ck,'GRU'),0,1.05))
  gr=np.mean(preds,0)
 record('GRU',gr)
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
   record(name,pt)
 old=np.load(B/'families/daily'/(tag+'.npz'))
 for family in ['Linear','LightGBM','GRU']:
  np.testing.assert_allclose(a[family+'_fixed'],old[family+'_fixed'],rtol=1e-5,atol=.02)
 np.savez_compressed(out,**a);print(tag,len(day),flush=True)
if __name__=='__main__':
 (D/'daily').mkdir(exist_ok=True)
 with ProcessPoolExecutor(4) as pool:list(pool.map(run,['A15_2017','A25_2018']+[f'{s}_{y}' for s in CAP for y in range(2017,2027 if s=='HillofTowie' else 2025)]))
