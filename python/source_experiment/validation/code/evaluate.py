"""Paired forecast contrasts, synchronized block bootstrap and retrospective groups."""
from collections import defaultdict
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

def stats(days):
    def calculate(v):
        return np.stack([np.sqrt(v[...,0]/v[...,4]),v[...,1]/v[...,4],np.sqrt(v[...,2]/v[...,4]),v[...,3]/v[...,4]],axis=-1)
    totals=days.sum(0);rm,ma,ref_rm,ref_ma=calculate(totals)
    n=len(days);rng=np.random.default_rng(2026);starts=rng.integers(0,n,(2000,(n+6)//7))
    ids=((starts[:,:,None]+np.arange(7))%n).reshape(2000,-1)[:,:n]
    draws=calculate(days[ids].sum(1));lo,hi=np.quantile(draws[:,:2]-draws[:,2:],[.025,.975],axis=0)
    return [int(totals[-1]),rm,ma,rm-ref_rm,ma-ref_ma,lo[0],hi[0],lo[1],hi[1]]
def run(root,units):
    pooled=defaultdict(list);results=[];direct=[];strata=[];counts=[]
    pairs=[('GRU-MAE','GRU-MSE'),('LAD-band','LAD-global'),('Ridge-band','Ridge-global'),('GRU-MAE','LAD'),('LAD-band','GRU-MAE')]
    for unit in units:
        with np.load(root/'cache'/f'{unit}_target.npz') as z:
            index=z['index'].astype('datetime64[D]');day=(index-index[0]).astype(int)
            cap=float(z['cap']);y=z['truth']*cap
            pb=np.broadcast_to(z['base'],y.shape)*cap;w=z['wind'];stop=z['stop']
            counts.append([unit,*z['counts']])
        pred={'Persistence':pb,'Persistence-clipped':np.clip(pb,0,cap*1.05)}
        for method in ['Ridge','LAD','GRU-MSE','GRU-MAE']:
            with np.load(root/'cache'/f'{unit}_{method}.npz') as z:pred.update({k:z[k]*cap for k in z.files})
        def contrast(a,b,j,collection,group):
            e=pred[a][:,j]-y[:,j];r=pred[b][:,j]-y[:,j]
            daily=np.column_stack([np.bincount(day,weights=v) for v in [e*e,abs(e),r*r,abs(r),np.ones(len(e))]])
            key=(group,a,b,j)
            if unit.startswith('T'):pooled[key].append(daily)
            collection.append([unit,a,b,(j+1)*10,*stats(daily)])
        for model,pr in pred.items():
            for j in range(6):contrast(model,'Persistence',j,results,'scores')
            e=pr[:,-1]-y[:,-1];groups={'low':w<5,'mid':(w>=5)&(w<11),'high':w>=11}
            if unit.startswith('T'):groups.update({'Stop':stop[:,-1],'No logged Stop':~stop[:,-1]})
            for label,mask in groups.items():
                if mask.any():strata.append([unit,model,label,int(mask.sum()),(e[mask]**2).sum(),abs(e[mask]).sum()])
        for a,b in pairs:contrast(a,b,5,direct,'direct')
    for (kind,a,b,j),data in pooled.items():
        assert len(data)==5 and len(set(map(len,data)))==1
        (direct if kind=='direct' else results).append(['Penmanshiel',a,b,10*(j+1),*stats(np.sum(data,axis=0))])
    cols=['unit','model','reference','lead','n','RMSE','MAE','dRMSE','dMAE','rmse_lo','rmse_hi','mae_lo','mae_hi']
    for name,values in [('scores',results),('direct_60min',direct)]:pd.DataFrame(values,columns=cols).to_csv(root/'results'/f'{name}.csv',index=False)
    df=pd.DataFrame(strata,columns=['unit','model','group','n','squared_sum','absolute_sum'])
    pooled_strata=df[df.unit.str.startswith('T')].groupby(['model','group'],as_index=False)[['n','squared_sum','absolute_sum']].sum().assign(unit='Penmanshiel')
    df=pd.concat([df,pooled_strata],ignore_index=True)
    df['RMSE']=np.sqrt(df.squared_sum/df.n);df['MAE']=df.absolute_sum/df.n
    df.to_csv(root/'results'/'stratified_60min.csv',index=False)
    pd.DataFrame(counts,columns=['unit','train','validation','test']).to_csv(root/'results'/'splits.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--include-private',action='store_true')
    a=p.parse_args();public=['T11','T12','T13','T14','T15'];run(a.root,(['A15','A25'] if a.include_private else [])+public)
