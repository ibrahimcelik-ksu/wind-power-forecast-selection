"""Six-lead GRU trained with squared or absolute loss (Adam, three seeds), used by all GRU experiments."""
import copy
import numpy as np
from scipy.special import expit

def initialize(kind, seed):
    rng=np.random.default_rng(seed)
    width=8
    def block(gates):
        return [rng.normal(0,1/np.sqrt(width+4),(width+4,width*gates)),np.zeros(width*gates)]
    params=block(2)+block(1);encoded=width
    return [a.astype(np.float32) for a in params+[rng.normal(0,.02,(encoded,6)),np.zeros(6)]]

def gru(x,w,b,wc,bc):
    h=np.zeros((len(x),len(b)//2),dtype=x.dtype);history=[]
    for xt in x.transpose(1,0,2):
        joined=np.c_[xt,h];z,r=np.split(expit(joined@w+b),2,axis=1)
        candidate_in=np.c_[xt,r*h];n=np.tanh(candidate_in@wc+bc)
        history.append((joined,candidate_in,z,r,n,h));h=z*h+(1-z)*n
    return h,history

def gru_back(history,w,wc,dh):
    dw=np.zeros_like(w);dbc=np.zeros(wc.shape[1],dtype=w.dtype);db=np.zeros(w.shape[1],dtype=w.dtype);dwc=np.zeros_like(wc)
    for joined,candidate_in,z,r,n,h in reversed(history):
        dn=dh*(1-z)*(1-n*n);dz=dh*(h-n)*z*(1-z);drh=(dn@wc.T)[:,4:]
        dg=np.c_[dz,drh*h*r*(1-r)];dw+=joined.T@dg;db+=dg.sum(0)
        dwc+=candidate_in.T@dn;dbc+=dn.sum(0);dh=dh*z+drh*r+(dg@w.T)[:,4:]
    return [dw,db,dwc,dbc]

def forward(x,params,kind):
    h,history=gru(x,*params[:4]);cache=history
    return h@params[4]+params[5],(h,cache)

def gradients(x,y,params,kind,loss):
    out,(h,cache)=forward(x,params,kind);dif=out-y
    if loss == 'MAE':
        dy=np.sign(dif)/dif.size
    else:
        dy=2*dif/dif.size
    dh=dy@params[4].T
    grad=gru_back(cache,params[0],params[2],dh)
    return [*grad,h.T@dy,dy.sum(0)]

def check_gradient(kind,loss):
    rng=np.random.default_rng(29);x=rng.normal(size=(3,5,4));y=rng.normal(size=(3,6))
    params=[q.astype(float) for q in initialize(kind,41)];grads=gradients(x,y,params,kind,loss)
    for par,g in zip(params,grads):
        j=np.unravel_index(np.argmax(abs(g)),g.shape);original=par[j];eps=1e-5
        par[j]=original+eps;hi=objective(forward(x,params,kind)[0]-y,loss)
        par[j]=original-eps;lo=objective(forward(x,params,kind)[0]-y,loss);par[j]=original
        assert np.isclose((hi-lo)/(2*eps),g[j],atol=1e-7,rtol=1e-4)

def predict(x,params,kind):
    return np.vstack([forward(x[i:i+512],params,kind)[0] for i in range(0,len(x),512)])

def objective(error,loss):
    if loss == 'MAE':
        return np.mean(np.abs(error))
    return np.mean(error**2)

def train(x,y,xv,yv,kind,seed,loss):
    params=initialize(kind,seed);m=[np.zeros_like(q) for q in params];v=copy.deepcopy(m)
    best=np.inf;step=0;rng=np.random.default_rng(43)
    for epoch in range(1,11):
        batches=rng.permutation(len(x))
        for i in range(0,len(x),192):
            idx=batches[i:i+192];grad=gradients(x[idx],y[idx],params,kind,loss);step+=1
            for j,g in enumerate(grad):
                m[j]=.9*m[j]+.1*g;v[j]=.999*v[j]+.001*g*g
                params[j]-=.002*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
        val=objective(predict(xv,params,kind)-yv,loss)
        if val<best:
            best=val;checkpoint=copy.deepcopy(params);best_epoch=epoch
    return checkpoint,best_epoch
