"""GAN in numpy: MLP generator/discriminator, manual backprop, Adam.
Latent 8 -> G: 64-64-64(sigmoid). D: 64-64-1(sigmoid).
Binary cross-entropy, alternating updates. Small/synthetic by design."""
import numpy as np

class Adam:
    def __init__(self,params,lr=0.001):
        self.m=[np.zeros_like(p) for p in params]; self.v=[np.zeros_like(p) for p in params]
        self.lr=lr; self.t=0
    def step(self,params,grads):
        self.t+=1
        for i,(p,g) in enumerate(zip(params,grads)):
            self.m[i]=0.9*self.m[i]+0.1*g; self.v[i]=0.999*self.v[i]+0.001*g*g
            p-=self.lr*(self.m[i]/(1-0.9**self.t))/(np.sqrt(self.v[i]/(1-0.999**self.t))+1e-8)

def _mlp(rng,sizes,scale_out=1.0):
    Ws=[]; bs=[]
    for a,b in zip(sizes[:-1],sizes[1:]):
        Ws.append(rng.normal(0,np.sqrt(2/a),(a,b))); bs.append(np.zeros(b))
    return Ws,bs

class Generator:
    def __init__(self,latent=8,hidden=64,out=64,seed=0):
        rng=np.random.default_rng(seed); self.latent=latent
        self.W,self.b=_mlp(rng,[latent,hidden,hidden,out])
    def params(self):
        p=[]
        for W,b in zip(self.W,self.b): p+=[W,b]
        return p
    def forward(self,z,cache=False):
        h=z; acts=[z]; pres=[]
        for i,(W,b) in enumerate(zip(self.W,self.b)):
            pre=h@W+b; pres.append(pre)
            h=1/(1+np.exp(-pre)) if i==len(self.W)-1 else np.where(pre>0,pre,0.2*pre)
            acts.append(h)
        return (h,acts,pres) if cache else h
    def backward(self,dout,acts,pres):
        grads_W=[None]*len(self.W); grads_b=[None]*len(self.b); dh=dout
        for i in reversed(range(len(self.W))):
            if i==len(self.W)-1: dh=dh*acts[i+1]*(1-acts[i+1])
            else: dh=dh*np.where(pres[i]>0,1.0,0.2)
            grads_W[i]=acts[i].T@dh; grads_b[i]=dh.sum(0)
            dh=dh@self.W[i].T
        grads=[]
        for W,b in zip(grads_W,grads_b): grads+=[W,b]
        return grads

class Discriminator:
    def __init__(self,in_dim=64,hidden=64,seed=1,linear=False):
        rng=np.random.default_rng(seed); self.linear=linear
        self.W,self.b=_mlp(rng,[in_dim,hidden,hidden,1])
    def params(self):
        p=[]
        for W,b in zip(self.W,self.b): p+=[W,b]
        return p
    def forward(self,x,cache=False):
        h=x; acts=[x]; pres=[]
        for i,(W,b) in enumerate(zip(self.W,self.b)):
            pre=h@W+b; pres.append(pre)
            if i==len(self.W)-1:
                h=pre if self.linear else 1/(1+np.exp(-pre))
            else:
                h=np.where(pre>0,pre,0.2*pre)
            acts.append(h)
        return (h,acts,pres) if cache else h
    def backward(self,dprob,acts,pres):
        """Returns (param grads, grad wrt input)."""
        grads_W=[None]*len(self.W); grads_b=[None]*len(self.b); dh=dprob
        for i in reversed(range(len(self.W))):
            if i==len(self.W)-1 and not self.linear: dh=dh*acts[i+1]*(1-acts[i+1])
            else: dh=dh*np.where(pres[i]>0,1.0,0.2)
            grads_W[i]=acts[i].T@dh; grads_b[i]=dh.sum(0)
            dh=dh@self.W[i].T
        grads=[]
        for W,b in zip(grads_W,grads_b): grads+=[W,b]
        return grads,dh

class GAN:
    def __init__(self,latent=8,hidden=64,seed=0):
        self.G=Generator(latent,hidden,seed=seed); self.D=Discriminator(hidden=hidden,seed=seed+1)
        self.latent=latent
    def sample(self,n,rng):
        return self.G.forward(rng.normal(0,1,(n,self.latent)))
    def train(self,X,epochs=300,batch=64,lr=0.001,lr_d=None,instance_noise=0.1,
              loss="wasserstein",n_critic=5,clip=0.01,seed=0):
        """loss='wasserstein' (default): critic with linear output,
        weight clipping, n_critic critic steps per generator step.
        loss='bce': original sigmoid discriminator, label smoothing.
        Plain BCE collapsed to one mode in our runs (see README), which
        is why the demo uses the Wasserstein variant."""
        if loss=="wasserstein": self.D.linear=True
        rng=np.random.default_rng(seed)
        opt_g=Adam(self.G.params(),lr); opt_d=Adam(self.D.params(),lr_d if lr_d else lr)
        self.history=[]; n=len(X)
        for ep in range(epochs):
            d_loss=g_loss=0.0
            for _ in range(n_critic if loss=="wasserstein" else 1):
                idx=rng.choice(n,batch,replace=False); real=X[idx]
                z=rng.normal(0,1,(batch,self.latent)); fake=self.G.forward(z)
                noise_sd=instance_noise*(1-ep/max(epochs,1))
                real_n=np.clip(real+rng.normal(0,noise_sd,real.shape),0,1)
                fake_n=np.clip(fake+rng.normal(0,noise_sd,fake.shape),0,1)
                grads_total=None
                if loss=="wasserstein":
                    # minimise mean(D(fake)) - mean(D(real))
                    for data,sign in [(real_n,-1.0),(fake_n,1.0)]:
                        score,acts,pres=self.D.forward(data,cache=True)
                        d_loss+=float(sign*np.mean(score))
                        g,_=self.D.backward(np.full_like(score,sign/batch),acts,pres)
                        grads_total=g if grads_total is None else [a+b for a,b in zip(grads_total,g)]
                else:
                    for data,target in [(real_n,0.9),(fake_n,0.0)]:
                        p,acts,pres=self.D.forward(data,cache=True); p=np.clip(p,1e-7,1-1e-7)
                        d_loss+=float(-np.mean(target*np.log(p)+(1-target)*np.log(1-p)))
                        g,_=self.D.backward((p-target)/batch/np.maximum(p*(1-p),1e-7),acts,pres)
                        grads_total=g if grads_total is None else [a+b for a,b in zip(grads_total,g)]
                opt_d.step(self.D.params(),grads_total)
                if loss=="wasserstein":
                    for W in self.D.W: np.clip(W,-clip,clip,out=W)
            # generator step
            z=rng.normal(0,1,(batch,self.latent))
            fake,g_acts,g_pres=self.G.forward(z,cache=True)
            out,d_acts,d_pres=self.D.forward(fake,cache=True)
            if loss=="wasserstein":
                g_loss=float(-np.mean(out))
                _,d_fake=self.D.backward(np.full_like(out,-1.0/batch),d_acts,d_pres)
            else:
                p=np.clip(out,1e-7,1-1e-7); g_loss=float(-np.mean(np.log(p)))
                _,d_fake=self.D.backward((p-1.0)/batch/np.maximum(p*(1-p),1e-7),d_acts,d_pres)
            opt_g.step(self.G.params(),self.G.backward(d_fake,g_acts,g_pres))
            if ep%50==0 or ep==epochs-1:
                self.history.append({"epoch":ep,"d_loss":round(d_loss,4),"g_loss":round(g_loss,4)})
        return self
