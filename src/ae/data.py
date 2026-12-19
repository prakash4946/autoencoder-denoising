"""Synthetic 8x8 pattern images: bars, crosses, rings, blobs.
Templates + jitter; Gaussian + salt noise for denoising task."""
import numpy as np

def template(kind):
    img=np.zeros((8,8))
    if kind==0: img[:,3:5]=1            # vertical bar
    elif kind==1: img[3:5,:]=1          # horizontal bar
    elif kind==2: img[3:5,:]=1; img[:,3:5]=1   # cross
    elif kind==3:                        # ring
        yy,xx=np.mgrid[0:8,0:8]; r=np.sqrt((xx-3.5)**2+(yy-3.5)**2)
        img[(r>2.2)&(r<3.4)]=1
    else:                                # two blobs
        img[1:3,1:3]=1; img[5:7,5:7]=1
    return img

def make_patterns(n=1200, seed=0):
    rng=np.random.default_rng(seed); X=[]; kinds=[]
    for _ in range(n):
        k=int(rng.integers(0,5)); img=template(k).copy()
        # random shift by -1..1 with zero fill
        dy,dx=rng.integers(-1,2,2)
        img=np.roll(np.roll(img,dy,axis=0),dx,axis=1)
        if dy>0: img[:dy]=0
        if dy<0: img[dy:]=0
        if dx>0: img[:,:dx]=0
        if dx<0: img[:,dx:]=0
        img=img*rng.uniform(0.8,1.0)
        X.append(img.ravel()); kinds.append(k)
    return np.array(X),np.array(kinds)

def add_noise(X, rng, sigma=0.35, salt=0.05):
    noisy=X+rng.normal(0,sigma,X.shape)
    mask=rng.random(X.shape)<salt; noisy[mask]=rng.random(mask.sum())
    return np.clip(noisy,0,1)

def make_anomalies(n=200, seed=5):
    """Out-of-distribution patterns: random blocks / checkerboard."""
    rng=np.random.default_rng(seed); X=[]
    for i in range(n):
        if i%2==0:
            img=(rng.random((8,8))<0.3).astype(float)
        else:
            img=np.indices((8,8)).sum(axis=0)%2
        X.append(np.asarray(img,float).ravel())
    return np.array(X)

def noise_sweep_levels():
    """(sigma, salt) pairs for robustness evaluation."""
    return [(0.15,0.02),(0.35,0.05),(0.55,0.10)]
