"""MLP denoising autoencoder in numpy with manual backprop + Adam.
64 -> 64 -> latent -> 64 -> 64 (sigmoid output), MSE loss."""
import numpy as np

class Adam:
    def __init__(self, params, lr=0.003):
        self.m=[np.zeros_like(p) for p in params]; self.v=[np.zeros_like(p) for p in params]
        self.lr=lr; self.t=0
    def step(self, params, grads):
        self.t+=1
        for i,(p,g) in enumerate(zip(params,grads)):
            self.m[i]=0.9*self.m[i]+0.1*g; self.v[i]=0.999*self.v[i]+0.001*g*g
            mh=self.m[i]/(1-0.9**self.t); vh=self.v[i]/(1-0.999**self.t)
            p-=self.lr*mh/(np.sqrt(vh)+1e-8)

class DenoisingAutoencoder:
    def __init__(self, input_dim=64, hidden=64, latent=12, seed=0):
        rng=np.random.default_rng(seed)
        def w(a,b): return rng.normal(0,np.sqrt(2/a),(a,b))
        self.W1,self.b1=w(input_dim,hidden),np.zeros(hidden)
        self.W2,self.b2=w(hidden,latent),np.zeros(latent)
        self.W3,self.b3=w(latent,hidden),np.zeros(hidden)
        self.W4,self.b4=w(hidden,input_dim),np.zeros(input_dim)
        self.latent=latent
    def params(self): return [self.W1,self.b1,self.W2,self.b2,self.W3,self.b3,self.W4,self.b4]
    def encode(self,X):
        h=np.maximum(X@self.W1+self.b1,0); return h@self.W2+self.b2
    def decode(self,Z):
        h=np.maximum(Z@self.W3+self.b3,0)
        return 1/(1+np.exp(-(h@self.W4+self.b4)))
    def forward(self,X): return self.decode(self.encode(X))
    def fit(self,X_noisy,X_clean,epochs=120,batch=64,lr=0.003,seed=0):
        rng=np.random.default_rng(seed); opt=Adam(self.params(),lr); self.history=[]
        n=len(X_clean)
        for ep in range(epochs):
            perm=rng.permutation(n); total=0.0
            for s in range(0,n,batch):
                idx=perm[s:s+batch]; x=X_noisy[idx]; y=X_clean[idx]; m=len(idx)
                # forward with caches
                z1=x@self.W1+self.b1; h1=np.maximum(z1,0)
                z=self.encode_from(h1); z3=z@self.W3+self.b3; h3=np.maximum(z3,0)
                out=1/(1+np.exp(-(h3@self.W4+self.b4)))
                total+=np.mean((out-y)**2)*m
                # backward
                dout=2*(out-y)/(m*y.shape[1])*out*(1-out)
                gW4=h3.T@dout; gb4=dout.sum(0)
                dh3=(dout@self.W4.T)*(z3>0); gW3=z.T@dh3; gb3=dh3.sum(0)
                dz=dh3@self.W3.T; gW2=h1.T@dz; gb2=dz.sum(0)
                dh1=(dz@self.W2.T)*(z1>0); gW1=x.T@dh1; gb1=dh1.sum(0)
                opt.step(self.params(),[gW1,gb1,gW2,gb2,gW3,gb3,gW4,gb4])
            if ep%20==0 or ep==epochs-1: self.history.append(round(float(total/n),5))
        return self
    def encode_from(self,h1): return h1@self.W2+self.b2
    def reconstruction_error(self,X):
        return np.mean((self.forward(X)-X)**2,axis=1)

def auroc(scores_pos, scores_neg):
    """Rank-based AUROC; pos should score higher."""
    pos=np.asarray(scores_pos); neg=np.asarray(scores_neg)
    allv=np.concatenate([pos,neg]); order=allv.argsort(); ranks=np.empty(len(allv))
    ranks[order]=np.arange(1,len(allv)+1)
    # average ranks for ties
    i=0; sorted_v=allv[order]
    while i<len(allv):
        j=i
        while j+1<len(allv) and sorted_v[j+1]==sorted_v[i]: j+=1
        if j>i: ranks[order[i:j+1]]=ranks[order[i:j+1]].mean()
        i=j+1
    return float((ranks[:len(pos)].sum()-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg)))

def interpolate_latent(ae, x_a, x_b, steps=5):
    """Decode points along the latent line between two inputs.
    Smooth transitions suggest a structured latent space; abrupt
    switches suggest memorised templates."""
    za,zb=ae.encode(x_a[None])[0],ae.encode(x_b[None])[0]
    alphas=np.linspace(0,1,steps)
    Z=np.stack([(1-a)*za+a*zb for a in alphas])
    return alphas, ae.decode(Z)

def per_group_mse(recon, clean, groups, group_names):
    out={}
    for g,name in enumerate(group_names):
        rows=groups==g
        if rows.sum(): out[name]=round(float(np.mean((recon[rows]-clean[rows])**2)),5)
    return out

def denoising_by_noise_level(ae, clean, add_noise_fn, levels, seed=3):
    """MSE of noisy input vs denoised output across noise levels —
    shows where the autoencoder stops helping."""
    rng=np.random.default_rng(seed); rows=[]
    for sigma,salt in levels:
        noisy=add_noise_fn(clean,rng,sigma=sigma,salt=salt)
        rows.append({"sigma":sigma,"salt":salt,
                     "mse_noisy":round(float(np.mean((noisy-clean)**2)),5),
                     "mse_denoised":round(float(np.mean((ae.forward(noisy)-clean)**2)),5)})
    return rows

def latent_statistics(ae, X):
    """Per-dimension latent mean/std — dead dimensions (std~0) mean
    the bottleneck is not using its full capacity."""
    Z=ae.encode(X)
    return {"latent_dim":int(Z.shape[1]),
            "mean_abs_activation":round(float(np.mean(np.abs(Z))),4),
            "per_dim_std":[round(float(v),4) for v in Z.std(axis=0)],
            "dead_dimensions_std_below_0.01":int(np.sum(Z.std(axis=0)<0.01))}

def compression_ratio(input_dim=64, latent=12):
    return round(input_dim/latent,2)
