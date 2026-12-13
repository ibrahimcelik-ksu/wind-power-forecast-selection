from control import D,B,P,CAP,get_year,inference
from folds import sample_balanced
from linear_control import lad
from gru_losses import train,predict
from sklearn.isotonic import IsotonicRegression
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
# Only the original pure operating-curve function is needed.
import ast
source=(B/'curve_test/experiment.py').read_text()
fn=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='operating_bands')
exec(compile(ast.Module(body=[fn],type_ignores=[]),'<original curve>', 'exec'))
def run(site):
 x,y,base,t,u=get_year(B/'run',site,2016);cap=CAP[site]
 trainpool=t+np.timedelta64(60,'m')<np.datetime64('2016-09-01')
 tr=sample_balanced(trainpool,u,6144)
 valid=(t>=np.datetime64('2016-09-01'))&(t+np.timedelta64(60,'m')<np.datetime64('2016-10-01'))
 va=sample_balanced(valid,u,1536);te=t>=np.datetime64('2016-10-01')
 mu=x[tr].mean((0,1),dtype='float64');sd=x[tr].std((0,1),dtype='float64').clip(1e-6)
 def inp(mask):return ((x[mask]-mu)/sd).astype('f')
 X,V,T,allv=map(inp,[tr,va,te,valid]);wind=x[:,-1,1];wv=wind[valid];wt=wind[te];uv=u[valid];ut=u[te]
 curves={}
 for unit in np.unique(u):
  m=trainpool&(u==unit);lo,hi=operating_bands(wind[m],base[m]).get('c1090',(np.nan,np.nan))
  curves[unit]=(lo,hi) if np.isfinite(lo+hi) and hi>lo else (5.,11.)
 def gate(w,ids):
  mask=np.zeros(len(w),bool)
  for unit,(lo,hi) in curves.items():mask|=(ids==unit)&(w>=lo)&(w<hi)
  return mask
 gv,gt=gate(wv,uv),gate(wt,ut);day=(pd.DatetimeIndex(t[te]).normalize()-pd.Timestamp('2016-10-01')).days.to_numpy()
 n=np.bincount(day);count=np.bincount(day,weights=gt,minlength=len(n));rv=gv.mean();data=dict(n=n,active=count,expected_val=n*rv)
 masked_rate=np.zeros(len(ut))
 for unit in np.unique(ut):
  m=ut==unit;h=np.bincount(day[m],minlength=len(n));k=np.bincount(day[m],weights=gt[m],minlength=len(n));masked_rate[m]=k[day[m]]/h[day[m]]
 placement=[]
 for family in ['Linear','GRU']:
  if family=='Linear':
   lm=lad(X.reshape(len(X),-1),y[tr])
   vp=np.clip(base[valid,None]+lm(allv.reshape(len(allv),-1)),0,1.05);tp=np.clip(base[te,None]+lm(T.reshape(len(T),-1)),0,1.05)
  else:
   def pad(a):return np.pad(a,((0,0),(0,0),(0,2)))
   vs=[];ts=[]
   for seed in (17,41,73):
    ck,_=train(pad(X),y[tr],pad(V),y[va],'GRU',seed,'MAE')
    vs.append(np.clip(base[valid,None]+predict(pad(allv),ck,'GRU'),0,1.05))
    ts.append(np.clip(base[te,None]+predict(pad(T),ck,'GRU'),0,1.05))
   vp=np.mean(vs,0);tp=np.mean(ts,0)
  def inc(pr,mask):return cap*(abs(pr-(base[mask,None]+y[mask]))-abs(y[mask]))
  dv=inc(vp,valid);dt=inc(tp,te)
  # Select location on September only. Each turbine retains its own target use rate.
  options=[]
  for offset in np.linspace(0,1,21):
   vm=np.zeros(len(wv),bool);tm=np.zeros(len(wt),bool)
   for unit in np.unique(ut):
    mv=uv==unit;mt=ut==unit
    if not mv.any():tm[mt]=gt[mt];continue
    q=gv[mv].mean();left=(1-q)*offset
    if q==0:continue
    lo=-np.inf if left==0 else np.quantile(wv[mv],left)
    hi=np.inf if left+q>=1-1e-12 else np.quantile(wv[mv],left+q)
    vm[mv]=(wv[mv]>=lo)&(wv[mv]<hi);tm[mt]=(wt[mt]>=lo)&(wt[mt]<hi)
   options.append(((vm*dv[:,-1]).mean(),offset,vm.mean(),tm))
  # include physical curve as a candidate so optimising can't worsen validation.
  options.append(((gv*dv[:,-1]).mean(),-1,gv.mean(),gt))
  _,ofs,vr,win=min(options,key=lambda v:v[0]);placement.append([site,family,ofs,rv,vr,gt.mean(),win.mean(),len(tr),valid.sum(),te.sum()])
  for key,weight in [('exact',masked_rate),('frozen',rv),('alternative',win),('continuous',1.)]:
   diff=dt*(gt-np.asarray(weight,dtype=float))[:,None]
   data[family+'_'+key]=np.stack([np.bincount(day,weights=d,minlength=len(n)) for d in diff.T],axis=1)
 np.savez_compressed(D/'q4'/(site+'_2016.npz'),**data)
 pd.DataFrame(placement,columns='site family placement validation_target validation_alternative test_curve test_alternative training_origins validation_origins test_origins'.split()).to_csv(D/'q4'/(site+'.csv'),index=False)
 print(site,te.sum(),flush=True)
if __name__=='__main__':
 (D/'q4').mkdir(exist_ok=True)
 with ProcessPoolExecutor(3) as ex:list(ex.map(run,CAP))
 inference(D/'q4','q4_results')
