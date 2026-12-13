"""From the project root. Refit archived GRUs and test December forecast choices."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
sys.path.insert(0,'validation/code')
import numpy as np,pandas as pd
from benchmark import windows
from gru_losses import train,predict
from evaluate import stats
def main(unit):
 yr,cap=(2016,1500) if unit=='A15' else (2017,2500)
 x,y,b,t,w,ix,_,(tr,v,e)=windows(pd.read_pickle('validation/data/'+unit+'.pkl'),cap,yr)
 pv=[];pt=[]
 for seed in (17,41,73):
  m,_=train(x[tr],y[tr],x[v],y[v],'GRU',seed,'MAE')
  for out,mask in [(pv,v),(pt,e)]:out.append(np.clip(b[mask]+predict(x[mask],m,'GRU'),0,1.05))
 pv=np.mean(pv,axis=0);pt=np.mean(pt,axis=0)
 np.testing.assert_allclose(pt,np.load('validation/cache/'+unit+'_GRU-MAE.npz')['GRU-MAE'],rtol=1e-6,atol=1e-7)
 band=np.digitize(w,[5,11]);day=(ix[e].normalize()-ix[e][0].normalize()).days.to_numpy()
 result=[]
 for j in range(6):
  gains=(abs(pv[:,j]-t[v,j])-abs(b[v,0]-t[v,j]))*cap
  for rule in ['global','band']:
   parts=[gains.mean()]*3 if rule=='global' else [gains[band[v]==k].mean() for k in (0,1,2)]
   selected=np.array(parts)[band[e]]<0
   z=(np.where(selected,pt[:,j],b[e,0])-t[e,j])*cap
   for ref,r in [('Persistence',b[e,0]),('GRU',pt[:,j])]:
    r=(r-t[e,j])*cap
    daily=np.stack([np.bincount(day,weights=a) for a in [z*z,abs(z),r*r,abs(r),np.ones(len(r))]],axis=1)
    result.append([unit,10*(j+1),rule,ref,*parts,selected.mean(),*stats(daily)])
 return result
if __name__=='__main__':
 with ProcessPoolExecutor(2) as ex:res=sum(ex.map(main,['A15','A25']),[])
 a=pd.DataFrame(res,columns='unit lead rule ref val_low val_mid val_high GRU_fraction n RMSE MAE dRMSE dMAE rm_lo rm_hi ma_lo ma_hi'.split());a.to_csv('access_revision/field_final/decision.csv',index=False)
 print(a.query('lead==60').to_string(index=False))
