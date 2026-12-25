"""Exploration inside the teaching part only (first 60% of the drive), five contiguous folds with a 5 s gap."""
import numpy as np, sys
from PIL import Image
sys.path.insert(0,'/home/mohhakami/Documents/papers/human_rat_choices/tools'); import eye_on_photos as E
D=E.listing('depth.txt'); dt=np.array([a for a,_ in D]); L=E.listing('rgb.txt'); T0=L[0][0]; end=(L[-1][0]-T0)*.6; CW,CH=400,225; OFF=[0,60,120,180,240]; X=[];N=[];T=[];O=[]
for a,f in L[::3]:
    if a-T0>end: break
    j=int(np.argmin(abs(dt-a)))
    if abs(dt[j]-a)>.03: continue
    g=np.asarray(Image.open(E.RAW/f).convert('L'),float); z=np.asarray(Image.open(E.RAW/D[j][1]),float)/5000
    for o in OFF:
        w=z[150:290,o+CW//2-70:o+CW//2+70]; ok=w>0
        if ok.mean()<.25: continue
        c=np.asarray(Image.fromarray(g[130:130+CH,o:o+CW].astype(np.uint8)).resize((64,36),Image.BOX),float); X.append((2*(c/255).reshape(9,4,16,4).mean((1,3))-1).ravel()); N.append(np.percentile(w[ok],10)); T.append(a-T0); O.append(o)
X=np.array(X);N=np.array(N);T=np.array(T); print(len(X),'views; quantiles of nearest',np.quantile(N,[.1,.25,.5,.75]).round(2))
def learn(X,y,seed,mode,les=8192,lr=.03):
    g=np.random.default_rng(seed); n0=144; mu,va=np.zeros(n0),np.full(n0,.01); kc=mode=='kc'; J=None
    if kc: h=np.random.default_rng(99); J=np.zeros((2048,n0)); [J.__setitem__((k,h.choice(n0,7,replace=False)),h.choice([-1,1],7)) for k in range(2048)]
    w=np.zeros(2048 if kc else n0); b=0.; pos=np.flatnonzero(y); neg=np.flatnonzero(~y)
    def ph(p):
        if not kc: return p
        u=p@J.T; th=np.partition(u,-71,axis=-1)[...,[-71]]; return (u>=th).astype(float)*.5
    for n in range(les):
        i=(pos if g.random()<.5 else neg)[g.integers(0,1<<30)%(len(pos) if False else 1)] if False else int(g.choice(pos if n%2 else neg)); k=1/min(n+2,500); d=X[i]-mu; mu+=k*d; va+=k*(d*d-va); p=ph((X[i]-mu)/(np.sqrt(va)+.01)); e=lr*(float(y[i])-E.sig(w@p+b)); w+=e*p; b+=e
    return lambda Q: ph((Q-mu)/(np.sqrt(va)+.01))@w+b
def norm(X): return (X-X.mean(1,keepdims=True))/(X.std(1,keepdims=True)+.05)
F=np.minimum((T/T.max()*5).astype(int),4)
for R in (1.5,2.0,2.5):
    y=N<R
    for nm,XX,md in (('raw linear',X,'lin'),('each picture normalised, linear',norm(X),'lin'),('normalised, 2,048 sparse cells',norm(X),'kc')):
        B=[];A=[]
        for f in range(5):
            v=F==f; tr=np.min(np.abs(T[:,None]-T[v][None,::20]),1)>5; tr&=~v
            if y[v].sum()<8 or (~y[v]).sum()<8: continue
            z=learn(XX[tr],y[tr],0,md)(XX[v]); B.append(E.bal(z,y[v])); A.append(E.auc(z,y[v]))
        print(f'reach {R}: blocked {y.mean():.2f} | {nm:32s} balanced {np.mean(B):.1f} {np.round(B).astype(int)} auc {np.mean(A):.1f}',flush=True)
