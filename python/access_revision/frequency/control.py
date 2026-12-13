from pathlib import Path
import sys
import numpy as np,pandas as pd
from scipy.stats import norm
D=Path(__file__).resolve().parent
B=D.parent; P=B.parent
sys.path[:0]=[str(B/'benchmark'),str(P/'validation/code'),str(B/'multisite')]
from folds import get_year,CAP
from benchmark import windows
families=['Linear','LightGBM','GRU']
def build(path):
 site,year=path.stem.rsplit('_',1);year=int(year);local=site in ('A15','A25')
 if local:
  x,y,b,t,w,ix,_,(_,va,te)=windows(pd.read_pickle(P/'validation/data'/f'{site}.pkl'),1500 if site=='A15' else 2500,year-1)
  wt,wv,date=w[te],w[va],ix[te];ut=np.zeros(len(wt));uv=np.zeros(len(wv))
 else:
  x,y,b,t,u=get_year(B/'run',site,year-1);v=t>=np.datetime64(f'{year}-01-01')-np.timedelta64(28,'D');wv,uv=x[v,-1,1],u[v]
  xt,_,_,date,ut=get_year(B/'run',site,year);wt=xt[:,-1,1]
 day=(pd.DatetimeIndex(date).normalize()-pd.Timestamp(f'{year}-01-01')).days.to_numpy()
 limits=pd.read_csv(path.with_name(path.stem+'_thresholds.csv')).query("rule=='c1090'")
 def admitted(w,u):
  mask=np.zeros(len(u),bool)
  for r in limits.itertuples():mask|=(u==r.unit)&(w>=r.lower)&(w<r.upper)
  return mask
 active=admitted(wt,ut);valid=np.isin(uv,limits.unit);rate=admitted(wv,uv)[valid].mean()
 assert active.sum()==limits.active.sum()
 with np.load(path) as z:
  n=z['n'];cnt=np.bincount(day,weights=active,minlength=len(n));np.testing.assert_array_equal(n,np.bincount(day))
  daily_rate=np.divide(cnt,n,out=np.zeros_like(cnt),where=n>0)
  data={'n':n,'active':cnt,'expected_val':rate*n}
  for m in families:
   base=z['Persist'][:,:,0];always=z[m+'_always'][:,:,0];curve=z[m+'_c1090'][:,:,0]
   for key,r in [('exact',daily_rate[:,None]),('frozen',rate),('continuous',1.)]:
    data[m+'_'+key]=curve-(base+r*(always-base))
  np.savez_compressed(D/'daily'/path.name,**data)
def inference(folder,output):
 rows=[];annual=[]
 for site in sorted({p.stem.rsplit('_',1)[0] for p in folder.glob('*.npz')}):
  blocks=[];rng=np.random.default_rng(76431)
  for path in sorted(folder.glob(site+'_*.npz')):
   with np.load(path) as z:
    keep=np.flatnonzero(z['n']); sl=slice(keep.min(),keep.max()+1);d={k:z[k][sl] for k in z.files};n=d['n'];L=len(n)
    starts=rng.integers(L,size=(2000,(L+6)//7));idx=((starts[:,:,None]+np.arange(7))%L).reshape(2000,-1)[:,:L];w=np.zeros((len(idx),L));np.add.at(w,(np.arange(len(idx))[:,None],idx),1)
    blocks.append((d,w));annual.append([site,path.stem[-4:],int(n.sum()),d['active'].sum()/n.sum(),d['expected_val'].sum()/n.sum()])
  N=sum(d['n'].sum() for d,w in blocks);bn=sum(w@d['n'] for d,w in blocks)
  for key in [k for k in blocks[0][0] if '_' in k and k!='expected_val']:
   est=sum(d[key].sum(0) for d,w in blocks)/N
   sim=sum(w@d[key] for d,w in blocks)/bn[:,None]
   lo,hi=np.quantile(sim,[.025,.975],axis=0);var=np.zeros(len(est))
   for d,w in blocks:
    u=d[key]-d['n'][:,None]*est
    var+=(u*u).sum(0)+sum(2*(1-j/7)*(u[j:]*u[:-j]).sum(0) for j in range(1,7))
   pv=2*norm.sf(abs(est)*N/np.sqrt(np.maximum(1e-20,var)))
   for i,val in enumerate(est):rows.append([site,*key.split('_',1),10*(i+1),N,val,lo[i],hi[i],pv[i]])
 df=pd.DataFrame(rows,columns='site model reference lead origins delta_kW lower95 upper95 p'.split());m=df.site.isin(CAP)&(df.lead==60)&(df.reference=='exact');ps=df.loc[m,'p'].sort_values();df.loc[ps.index,'p_holm']=np.minimum(1,np.maximum.accumulate(ps.values*np.arange(len(ps),0,-1)))
 df.to_csv(D/(output+'.csv'),index=False);pd.DataFrame(annual,columns=['site','year','origins','test_use','validation_use']).to_csv(D/(output+'_use.csv'),index=False)
if __name__=='__main__':
 (D/'daily').mkdir(exist_ok=True)
 for path in sorted((B/'curve_test/daily').glob('*.npz')):build(path)
 inference(D/'daily','matched')
