"""Paired year-stratified day-block inference for revised operating-curve rules."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import norm
from itertools import product
D=Path(__file__).resolve().parent
def summarize():
 thresholds=pd.concat([pd.read_csv(f).assign(site=f.stem.rsplit('_',2)[0]) for f in sorted((D/'daily').glob('*_thresholds.csv'))])
 thresholds.to_csv(D/'thresholds.csv',index=False)
 rows=[];annual=[]
 for site in ['A15','A25','Penmanshiel','Kelmarsh','HillofTowie']:
  files=sorted((D/'daily').glob(site+'_*.npz'));assert len(files)=={'A15':1,'A25':1,'Penmanshiel':8,'Kelmarsh':8,'HillofTowie':10}[site]
  blocks=[];rng=np.random.default_rng(945)
  for path in files:
   with np.load(path) as z:
    n=z['n'];s=np.flatnonzero(n);sl=slice(s[0],s[-1]+1);n=n[sl]
    start=rng.integers(len(n),size=(2000,(len(n)+6)//7));idx=((start[:,:,None]+np.arange(7))%len(n)).reshape(2000,-1)[:,:len(n)]
    w=np.zeros((2000,len(n)));np.add.at(w,(np.arange(2000)[:,None],idx),1)
    blocks.append((int(path.stem[-4:]),n,w,{k:z[k][sl] for k in z.files if k!='n'}))
  N=sum(n.sum() for _,n,_,_ in blocks);bn=sum(w@n for _,n,w,_ in blocks)
  def score(x):return np.stack([x[...,0],np.sqrt(x[...,1])],axis=-1)
  pt={};boot={}
  for k in blocks[0][-1]:
   pt[k]=score(sum(z[k].sum(0) for _,_,_,z in blocks)/N)
   boot[k]=score((sum(w@z[k].reshape(len(n),12) for _,n,w,z in blocks)/bn[:,None]).reshape(2000,6,2))
  for fam,rule,ref in product(['Linear','LightGBM','GRU'],['c1090','c0595','c2080'],['fixed','always','Persist']):
   a=fam+'_'+rule;b=fam+'_'+ref if ref!='Persist' else ref
   d=pt[a]-pt[b];lim=np.quantile(boot[a]-boot[b],[.025,.975],axis=0)
   for y,n,_,z in blocks:annual.append([site,y,n.sum(),fam,rule,ref,(z[a][:,-1,0]-z[b][:,-1,0]).sum()/n.sum()])
   for j in range(6):
    var=0
    for _,n,_,z in blocks:
     u=z[a][:,j,0]-z[b][:,j,0]-n*d[j,0];var+=u@u+sum(2*(1-h/7)*(u[h:]@u[:-h]) for h in range(1,7))
    p=2*norm.sf(abs(d[j,0])*N/np.sqrt(var)) if var>0 else 1.
    rows.append([site,fam,rule,ref,10*(j+1),N,*pt[a][j],*pt[b][j],*d[j],lim[0,j,0],lim[1,j,0],p])
 r=pd.DataFrame(rows,columns='site family rule ref lead n MAE RMSE ref_MAE ref_RMSE dMAE dRMSE lo hi p'.split());m=(r.rule=='c1090')&(r.ref=='fixed')&(r.lead==60)&~r.site.isin(['A15','A25'])
 v=r.loc[m,'p'].to_numpy();q=np.argsort(v);adj=np.empty(len(v));adj[q]=np.minimum(1,np.maximum.accumulate(v[q]*np.arange(len(v),0,-1)));r.loc[m,'p_holm']=adj;r.to_csv(D/'scores.csv',index=False)
 pd.DataFrame(annual,columns='site year n family rule ref dMAE'.split()).to_csv(D/'annual.csv',index=False)
 print(thresholds.query("rule=='c1090'").groupby('site')[['lower','upper','fallback']].agg(['median','sum','count']).round(2));print(r.query("lead==60 and rule=='c1090' and ref=='fixed'")[['site','family','dMAE','lo','hi','p_holm']].round(3).to_string(index=False))
if __name__=='__main__':summarize()
