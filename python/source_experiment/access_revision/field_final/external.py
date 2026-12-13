from pathlib import Path
import sys,numpy as np,pandas as pd
sys.path.insert(0,'validation/code')
from evaluate import stats
from collections import defaultdict
days=defaultdict(list)
for i in range(11,16):
 z=np.load(f'validation/cache/T{i}_target.npz')
 date=pd.DatetimeIndex(z['index']).normalize()
 day=(date-pd.Timestamp('2018-01-01')).days
 mid=(z['wind']>=5)&(z['wind']<11)
 gru=np.load(f'validation/cache/T{i}_GRU-MAE.npz')['GRU-MAE']
 for j in range(6):
  p=z['base'][:,0];target=z['truth'][:,j];e=(np.where(mid,gru[:,j],p)-target)*2050
  for ref,pred in [('GRU',gru[:,j]),('Persistence',p)]:
   r=(pred-target)*2050
   days[(j,ref)].append(np.stack([np.bincount(day,weights=a,minlength=90) for a in [e**2,abs(e),r**2,abs(r),np.ones(len(r))]],axis=1))
df=pd.DataFrame([[10*(j+1),ref,*stats(np.sum(v,axis=0))] for (j,ref),v in days.items()],columns='lead ref n RMSE MAE dRMSE dMAE rm_lo rm_hi ma_lo ma_hi'.split());df.to_csv('access_revision/field_final/external.csv',index=False);print(df.tail(2))
