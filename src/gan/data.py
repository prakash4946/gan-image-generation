"""Synthetic 8x8 pattern distribution with 4 known modes.
Modes let us measure mode coverage exactly instead of eyeballing."""
import numpy as np
MODES=["top_bar","bottom_bar","left_bar","right_bar"]
def template(mode):
    img=np.full((8,8),0.05)
    if mode==0: img[1:3,:]=0.95
    elif mode==1: img[5:7,:]=0.95
    elif mode==2: img[:,1:3]=0.95
    else: img[:,5:7]=0.95
    return img
TEMPLATES=np.stack([template(m).ravel() for m in range(4)])

def make_dataset(n=1600, seed=0):
    rng=np.random.default_rng(seed); modes=rng.integers(0,4,n)
    X=TEMPLATES[modes]+rng.normal(0,0.06,(n,64))
    return np.clip(X,0,1), modes

def nearest_mode(X):
    """Assign each sample to closest template (MSE)."""
    d=((X[:,None,:]-TEMPLATES[None,:,:])**2).mean(axis=2)
    return d.argmin(axis=1), d.min(axis=1)
