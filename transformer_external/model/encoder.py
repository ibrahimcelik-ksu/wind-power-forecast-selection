"""Single-layer, two-head encoder. Only its final output position enters the readout."""
import numpy as np
import jax
import jax.numpy as j
from jax import tree_util

def initialize(seed):
    rng=np.random.default_rng(seed)
    def affine(i,o):
        limit=np.sqrt(6/(i+o))
        return j.asarray(rng.uniform(-limit,limit,(i,o)),dtype=j.float32),j.zeros(o)
    return dict(embed=affine(2,16),pos=j.asarray(rng.normal(0,.02,(24,16)),dtype=j.float32),
                qkv=affine(16,48),out=affine(16,16),ff1=affine(16,32),ff2=affine(32,16),
                read=affine(16,6),norm1=(j.ones(16),j.zeros(16)),norm2=(j.ones(16),j.zeros(16)))

def linear(x,p):return x@p[0]+p[1]
def norm(x,p):
    c=x-j.mean(x,axis=-1,keepdims=True)
    return p[0]*c*jax.lax.rsqrt(j.mean(c*c,axis=-1,keepdims=True)+1e-5)+p[1]

@jax.jit
def forward(p,x):
    z=linear(x,p['embed'])+p['pos']
    q,k,v=[a.reshape(-1,24,2,8).transpose(0,2,1,3) for a in j.split(linear(z,p['qkv']),3,axis=-1)]
    att=jax.nn.softmax((q[:,:,-1:,:]@k.swapaxes(-1,-2))/np.sqrt(8.),axis=-1)
    z=norm(z[:,-1,:]+linear((att@v).reshape(-1,16),p['out']),p['norm1'])
    z=norm(z+linear(jax.nn.relu(linear(z,p['ff1'])),p['ff2']),p['norm2'])
    return linear(z,p['read'])

@jax.jit
def batch(p,m,v,t,x,y,mask):
    def loss(w):return j.sum(j.mean(j.abs(forward(w,x)-y),axis=1)*mask)/j.sum(mask)
    g=jax.grad(loss)(p)
    m=tree_util.tree_map(lambda a,b:.9*a+.1*b,m,g)
    v=tree_util.tree_map(lambda a,b:.999*a+.001*b*b,v,g)
    p=tree_util.tree_map(lambda a,b,c:a-.002*(b/(1-.9**t))/(j.sqrt(c/(1-.999**t))+1e-8),p,m,v)
    return p,m,v

def predict(p,x):
    chunks=np.array_split(x,max(1,(len(x)+2047)//2048))
    return np.concatenate([np.asarray(forward(p,chunk)) for chunk in chunks])

def train(x,y,vx,vy,seed):
    p=initialize(seed);m=tree_util.tree_map(j.zeros_like,p);v=m
    rng=np.random.default_rng(43);t=0;score=np.inf
    for epoch in range(1,11):
        ids=rng.permutation(len(x))
        for start in range(0,len(ids),192):
            sel=ids[start:start+192];mask=np.arange(192)<len(sel);sel=np.resize(sel,192);t+=1
            p,m,v=batch(p,m,v,t,x[sel],y[sel],mask.astype('f'))
        val=np.mean(np.abs(predict(p,vx)-vy))
        if val<score:best=p;best_epoch=epoch;score=val
    return best,best_epoch
