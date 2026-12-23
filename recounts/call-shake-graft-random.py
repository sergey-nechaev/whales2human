import csv,math,re,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.io import loadmat
A=Path("."); C=defaultdict(set)
for r in csv.DictReader(open(A/"in/retagged.csv",encoding="utf-8-sig")):
    try: t,n=float(r["TsTo"]),int(float(r["nClicks"]))
    except ValueError: continue
    if not math.isfinite(t) or n<2: continue
    g=[float(r[f"ICI{k}"] or "nan") for k in range(1,min(n,41))]
    C[r["Tag"].strip()].add((t,t+sum(x for x in g if x==x and x>0)))
SEED=int(sys.argv[1]); rng=np.random.default_rng(1613+SEED); (A/f'hushr/{SEED}').mkdir(parents=True,exist_ok=True)
for f in sorted((A/"in/S06").glob("*prh*.mat")):
    tag="sw"+f.name[5:9]; d=loadmat(f); fs=float(d["fs"].item()); n=len(d["p"])
    w=[(max(0,int((a-.8)*fs)),int(math.ceil((b+.8)*fs))) for a,b in sorted(C.get(tag,()))]; w=[x for x in w if x[1]<n-1]
    busy=np.zeros(n,bool)
    for a,b in w: busy[a:b+1]=1
    cum=np.append(0,np.cumsum(busy)); sham=[]
    for a,b in w:
        for _ in range(200):
            s=int(rng.uniform(10,60)*fs)*rng.choice([-1,1]); x,y=a+s,b+s
            if x>0 and y<n-1 and cum[y+1]==cum[x]: sham.append((x,y)); break
    out=[len(w),len(sham)]
    for mode,win in (("hush",w),("sham",sham)):
        m=np.zeros(n,bool)
        for a,b in win: m[a:b+1]=1
        edge=np.flatnonzero(np.diff(np.r_[0,m.astype(int),0])); runs=list(zip(edge[::2],edge[1::2]-1)); far=[]; src=[]
        both=np.append(0,np.cumsum(busy|m))
        for a,b in runs:
            L=b-a+3; best=None   # samples a-1 .. b+1
            for k in range(0,int(600*fs)):
                for x in (a-1-L-k,b+2+k):
                    if x>=0 and x+L<=n and both[x+L]==both[x]: best=x; break
                if best is not None: break
            near=[x for x in rng.integers(a-1-int(60*fs)-L,b+2+int(60*fs),400) if x>=0 and x+L<=n and both[x+L]==both[x] and (x+L<=a-1 or x>=b+2)]
            if near: best=int(near[0])
            src.append(best); far.append(k/fs)
        i=np.arange(n); res={}
        for k in ("Aw","Mw","pitch","roll","head"):
            if k not in d: continue
            X=d[k].astype(float).reshape(n,-1).copy(); Y=X.copy()
            for c in range(X.shape[1]):
                for (a,b),x0 in zip(runs,src):
                    if x0 is None or a<1 or b+1>=n: continue
                    L=b-a+3; t=np.linspace(0,1,L); own=Y[a-1:b+2,c]; seg=Y[x0:x0+L,c]
                    if not(np.isfinite(own[[0,-1]]).all() and np.isfinite(seg).all()): continue
                    if k in("roll","head"):
                        seg=np.unwrap(seg); z=own[0]+t*np.angle(np.exp(1j*(own[-1]-own[0])))
                    else: z=own[0]+t*(own[-1]-own[0])
                    z=z+seg-(seg[0]+t*(seg[-1]-seg[0]))
                    if k in("roll","head"): z=np.angle(np.exp(1j*z))
                    X[a:b+1,c]=z[1:-1]
            res[k]=X.reshape(d[k].shape)
        np.savez(A/f"hushr/{SEED}/{f.name}-{mode}.npz",**{k:v.astype(np.float32) for k,v in res.items()}); out+=[len(runs),sum(x is None for x in src),round(float(np.median(far)),1) if far else 0,round(float(max(far)),0) if far else 0]
