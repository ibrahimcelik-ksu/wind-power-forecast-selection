"""Turbine-stratified, annual out-of-sample evaluation of a frozen local decision rule."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
proj=Path(__file__).resolve().parents[2];root=proj/'access_revision/run';dest=Path(__file__).resolve().parent
sys.path[:0]=[str(proj/'access_revision/benchmark'),str(proj/'validation/code')]
from folds import CAP,get_year,sample_balanced
from gru_losses import train,predict
from linear_control import lad
def run(fold):
 site,ys=fold.split('_');yr=int(ys);cap=CAP[site];out=dest/'daily'/(fold+'.npz')
 if out.exists():return
 with threadpool_limits(1):
  x,y,p,t,u=get_year(root,site,yr-1);split=np.datetime64(f'{yr}-01-01')-np.timedelta64(28,'D')
  tr=sample_balanced(t+np.timedelta64(60,'m')<split,u,6144);va=sample_balanced(t>=split,u,1536)
  xt,yt,pt,tt,ut=get_year(root,site,yr);vb=np.digitize(x[va,-1,1],[5,11]);tb=np.digitize(xt[:,-1,1],[5,11])
  mu=x[tr].mean((0,1),dtype='float64');sd=x[tr].std((0,1),dtype='float64').clip(.000001)
  def scale(a):return np.pad(((a-mu)/sd).astype('f'),((0,0),(0,0),(0,2)))
  X,V,T=scale(x[tr]),scale(x[va]),scale(xt);del xt,x
  preds=[];vals=[]
  for seed in [17,41,73]:
   ck,_=train(X,y[tr],V,y[va],'GRU',seed,'MAE')
   preds.append(np.clip(pt[:,None]+predict(T,ck,'GRU'),0,1.05))
   vals.append(np.clip(p[va,None]+predict(V,ck,'GRU'),0,1.05))
  gru=np.mean(preds,0);vgru=np.mean(vals,0);f=lad(X[:,:,:2].reshape(len(X),48),y[tr]);lin=np.clip(pt[:,None]+f(T[:,:,:2].reshape(len(T),48)),0,1.05)
  diff=abs(vgru-(y[va]+p[va,None]))-abs(y[va]);choose=np.stack([diff[vb==k].mean(0)<0 if (vb==k).any() else diff.mean(0)<0 for k in range(3)])
  idx=pd.DatetimeIndex(tt).normalize();day=(idx-pd.Timestamp(f'{yr}-01-01')).days.to_numpy()
  a={'n':np.bincount(day),'choose':choose,'units':np.unique(ut),'bands':np.bincount(tb,minlength=3)}
  ps=pt[:,None];truth=yt+ps
  for name,pr in [('Persist',ps),('GRU',gru),('Fixed',np.where((tb==1)[:,None],gru,ps)),('Local',np.where(choose[tb],gru,ps)),('Linear',lin),('Global',np.where(diff.mean(0)<0,gru,ps))]:
   err=(pr-truth)*cap
   a[name]=np.stack([np.stack([np.bincount(day,weights=abs(e)),np.bincount(day,weights=e**2)],axis=1) for e in err.T],axis=1)
  np.savez_compressed(out,**a);print(fold,len(T),flush=True)
if __name__=='__main__':
 (dest/'daily').mkdir(exist_ok=True)
 with ProcessPoolExecutor(3) as ex:list(ex.map(run,[f'{site}_{year}' for site in sorted(CAP) for year in range(2017, 2027 if site=='HillofTowie' else 2025)]))
