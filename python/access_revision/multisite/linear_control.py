import numpy as np
from scipy.optimize import minimize
def lad(x,y):
    eps=.0005;penalty=.01
    x=np.column_stack((np.ones(len(x)),x)).astype(float);target=y.astype(float)
    shape=(x.shape[1],y.shape[1])
    def fn(coef):
        b=coef.reshape(shape);err=x@b-target;radius=np.sqrt(err**2+eps**2)
        obj=(radius-eps).sum()/len(x)+penalty/2*(b[1:]**2).sum()
        g=x.T@(err/radius)/len(x);g[1:]+=penalty*b[1:]
        return obj,g.ravel()
    fit=minimize(fn,np.zeros(np.prod(shape)),jac=True,method='L-BFGS-B',options={'maxiter':6000,'ftol':1e-10,'gtol':1e-6,'maxcor':15})
    if not fit.success:raise RuntimeError(fit.message)
    b=fit.x.reshape(shape)
    return lambda xx:xx@b[1:]+b[0]

