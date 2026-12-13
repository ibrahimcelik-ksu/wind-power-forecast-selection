from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import norm
D=Path(__file__).resolve().parent
pairs=[('Fixed','Persist'),('Fixed','GRU'),('Local','Fixed'),('Global','Fixed'),('Fixed','Linear'),('Linear','Persist'),('Local','Persist'),('GRU','Persist')]
def weights(n,rng):
 start=rng.integers(n,size=(2000,(n+6)//7))
 idx=((start[:,:,None]+np.arange(7))%n).reshape(2000,-1)[:,:n]
 w=np.zeros((2000,n));np.add.at(w,(np.arange(len(w))[:,None],idx),1.)
 return w
def holm(p):
 p=np.array(p);idx=np.argsort(p);v=p.copy();v[idx]=np.minimum(1,np.maximum.accumulate(p[idx]*np.arange(len(idx),0,-1)));return v
def main():
 allrows=[];annual=[];cal=[];season=[]
 for site in ['Penmanshiel','Kelmarsh','HillofTowie']:
  folds=sorted((D/'daily').glob(site+'_*.npz')); assert len(folds)==(10 if site=='HillofTowie' else 8)
  a={};ns=[];ww=[];rng=np.random.default_rng(20261203);meta=[]
  for f in folds:
   yr=int(f.stem.split('_')[1]);z=np.load(f);n=z['n'];sl=slice(np.flatnonzero(n)[0],np.flatnonzero(n)[-1]+1);k=n[sl];w=weights(len(k),rng);ww.append(w);ns.append(k);meta.append((yr,np.arange(len(n))[sl]))
   for name in sorted(set(sum((list(p) for p in pairs),[]))):a.setdefault(name,[]).append(z[name][sl])
   for j in range(6):cal.append([site,yr,(j+1)*10,*z['choose'][:,j].astype(int)])
   for m,r in pairs:annual.append([site,yr,int(k.sum()),len(z['units']),m,r,(z[m][sl,-1,0]-z[r][sl,-1,0]).sum()/k.sum()])
  nw=sum(w@k for k,w in zip(ns,ww));N=sum(k.sum() for k in ns)
  def score(v):return np.stack((v[...,0],np.sqrt(v[...,1])),axis=-1)
  point={m:score(sum(x.sum(0) for x in vv)/N) for m,vv in a.items()}
  draws={m:score((sum(w@x.reshape(len(w.T),12) for w,x in zip(ww,vv))/nw[:,None]).reshape(2000,6,2)) for m,vv in a.items()}
  for m,r in pairs:
   d=point[m]-point[r];lo,hi=np.quantile(draws[m]-draws[r],[.025,.975],axis=0)
   for j in range(6):
    v=0.
    for x,y,k in zip(a[m],a[r],ns):
     u=x[:,j,0]-y[:,j,0]-k*d[j,0]
     v+=u@u+sum(2*(1-h/7)*(u[h:]@u[:-h]) for h in range(1,7))
    se=np.sqrt(max(v,0))/N
    allrows.append([site,m,r,10*(j+1),N,*point[m][j],*d[j],lo[j,0],hi[j,0],lo[j,1],hi[j,1],2*norm.sf(abs(d[j,0])/se) if se else 1.])
   for seasonname,months in [('DJF',[12,1,2]),('MAM',[3,4,5]),('JJA',[6,7,8]),('SON',[9,10,11])]:
    ds=cnt=0
    for (yr,dt),x,y,k in zip(meta,a[m],a[r],ns):
     mask=np.isin((pd.Timestamp(f'{yr}-01-01')+pd.to_timedelta(dt,unit='D')).month,months);ds+=(x[mask,-1,0]-y[mask,-1,0]).sum();cnt+=k[mask].sum()
    season.append([site,seasonname,m,r,cnt,ds/cnt])
 f=pd.DataFrame(allrows,columns='site model ref lead n MAE RMSE dMAE dRMSE mae_lo mae_hi rmse_lo rmse_hi p'.split());f['adjusted_p']=np.nan
 sel=(f.lead==60)&(f.model=='Fixed')&f.ref.isin(['GRU','Persist']);f.loc[sel,'adjusted_p']=holm(f.loc[sel,'p'])
 f.to_csv(D/'scores.csv',index=False);pd.DataFrame(annual,columns='site year n turbines model ref dMAE'.split()).to_csv(D/'annual.csv',index=False);pd.DataFrame(cal,columns='site year lead low middle high'.split()).to_csv(D/'choices.csv',index=False);pd.DataFrame(season,columns='site season model ref n dMAE'.split()).to_csv(D/'seasons.csv',index=False)
 print(f.query("lead==60 and model=='Fixed'")[['site','ref','n','dMAE','mae_lo','mae_hi','adjusted_p']].round(3).to_string(index=False))
if __name__=='__main__':main()
