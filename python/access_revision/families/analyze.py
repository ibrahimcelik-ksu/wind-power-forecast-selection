from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import norm
D=Path(__file__).resolve().parent
def weights(n,rng):
 idx=((rng.integers(n,size=(2000,(n+6)//7))[:,:,None]+np.arange(7))%n).reshape(2000,-1)[:,:n]
 w=np.zeros((2000,n));np.add.at(w,(np.arange(2000)[:,None],idx),1);return w
def holm(x):
 q=np.argsort(x);r=np.empty(len(x));r[q]=np.minimum(1,np.maximum.accumulate(np.array(x)[q]*np.arange(len(x),0,-1)));return r
def main():
 rows=[];inter=[];annual=[];choices=[]
 for site in ['A15','A25','Penmanshiel','Kelmarsh','HillofTowie']:
  folds=sorted((D/'daily').glob(site+'_*.npz'));assert len(folds)=={'A15':1,'A25':1,'Penmanshiel':8,'Kelmarsh':8,'HillofTowie':10}[site]
  rng=np.random.default_rng(84629);counts=[];w=[];data={}
  for path in folds:
   with np.load(path) as z:
    n=z['n'];positive=np.flatnonzero(n);sl=slice(positive[0],positive[-1]+1);n=n[sl];counts.append(n);w.append(weights(len(n),rng))
    for key in z.files:
     if key=='n':continue
     if key.endswith('choices'):
      for j,values in enumerate(z[key].T):choices.append([site,path.stem[-4:],key.split('_')[0],10*(j+1),*values.astype(int)])
     else:data.setdefault(key,[]).append(z[key][sl])
    for family in ['Linear','LightGBM','GRU']:
     for j in range(6):
      def lev(k):return z[k][sl,j,0].sum()/n.sum()
      annual.append([site,path.stem[-4:],family,10*(j+1),n.sum(),lev(family+'_fixed')-lev('Persist'),lev(family+'_fixed')-lev(family+'_always')])
  N=sum(n.sum() for n in counts);bw=sum(W@n for W,n in zip(w,counts))
  def convert(a):return np.stack((a[...,0],np.sqrt(a[...,1])),axis=-1)
  point={k:convert(sum(z.sum(0) for z in v)/N) for k,v in data.items()}
  boot={k:convert((sum(W@z.reshape(len(z),12) for W,z in zip(w,v))/bw[:,None]).reshape(2000,6,2)) for k,v in data.items()}
  for f in ['Linear','LightGBM','GRU']:
   for a,b in [('fixed','persist'),('fixed','always'),('local','fixed'),('local','persist'),('always','persist')]:
    A=f+'_'+a;B='Persist' if b=='persist' else f+'_'+b;d=point[A]-point[B];lo,hi=np.quantile(boot[A]-boot[B],[.025,.975],axis=0)
    for j in range(6):
     var=0
     for n,t,r in zip(counts,data[A],data[B]):
      u=t[:,j,0]-r[:,j,0]-n*d[j,0];var+=u@u+sum(2*(1-h/7)*(u[h:]@u[:-h]) for h in range(1,7))
     pv=2*norm.sf(abs(d[j,0])*N/np.sqrt(var)) if var>0 else 1.
     rows.append([site,f,a,b,10*(j+1),N,*point[A][j],*point[B][j],*d[j],lo[j,0],hi[j,0],lo[j,1],hi[j,1],pv])
   if f!='GRU':
    A=f+'_fixed';B=f+'_always';C='GRU_fixed';E='GRU_always'
    v=(point[A]-point[B])-(point[C]-point[E]);q=np.quantile((boot[A]-boot[B])-(boot[C]-boot[E]),[.025,.975],axis=0)
    for j in range(6):inter.append([site,f,10*(j+1),v[j,0],q[0,j,0],q[1,j,0]])
 df=pd.DataFrame(rows,columns='site family policy ref lead n MAE RMSE ref_MAE ref_RMSE dMAE dRMSE mae_lo mae_hi rmse_lo rmse_hi p'.split());mask=(df.lead==60)&(df.policy=='fixed')&df.ref.isin(['always','persist'])&~df.site.isin(['A15','A25']);df['p_holm']=np.nan;df.loc[mask,'p_holm']=holm(df.loc[mask,'p']);df.to_csv(D/'scores.csv',index=False)
 for name,values,cols in [('annual',annual,'site year family lead n fixed_minus_persistence fixed_minus_always'),('interaction',inter,'site family lead delta lo hi'),('choices',choices,'site year family lead low mid high')]:pd.DataFrame(values,columns=cols.split()).to_csv(D/(name+'.csv'),index=False)
 print(df.query("lead==60 and policy=='fixed' and ref=='always'")[['site','family','dMAE','mae_lo','mae_hi','p_holm']].round(3).to_string(index=False))
if __name__=='__main__':main()
