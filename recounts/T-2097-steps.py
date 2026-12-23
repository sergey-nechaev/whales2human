import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import warnings; warnings.filterwarnings("ignore")
from importlib import import_module
globals().update(vars(import_module("T-2097-hour")))
# *
h=sys.argv[1]; T={n:load(f"{h}/{n}-whales.csv") for n in("test","development")}
for n,D in T.items():
    P,C=pairs(D,1); s=[diff(D,P,C,q) for q in range(4)]; days=sorted({d for m in s for d in m})
    def est(x): return np.mean([sum(a for d,(a,w) in m.items() if d!=x)/sum(w for d,(a,w) in m.items() if d!=x) for m in s])
    l=sorted((est(d),d) for d in days); print(n,"all %.3f"%est(None),"lowest",l[:3],"highest",l[-2:], "sites",{k:sum(d.startswith(k) for d in days) for k in("ble","sav","wil","chb")})
    gap=abs(D["h"][:,None]-D["h"])
    for o in (0,1):
        P,C=pairs(D,o); r=np.random.default_rng(3)
        for lab,K in [("same",P["same"])]+[(f"{a}-{b}h",P["hour"]&(gap>=a)&(gap<b+1e-9)) for a,b in((.2,.5),(.5,1),(1,1.5))]:
            # mean of four measures, days redrawn jointly
            v=[day(*vals(D,K,C,q)) for q in range(4)]; u=sorted({d for a in v for d in a[0]}); A=np.zeros((len(u),4)); W=A.copy()
            for q,a in enumerate(v):
                ix=[u.index(d) for d in a[0]]; A[ix,q]=a[1]; W[ix,q]=a[2]
            i=r.integers(0,len(u),(8000,len(u))); x=np.nanmean(A[i].sum(1)/W[i].sum(1),1)
            print(n,"strangers" if o else "all",lab,F((np.mean(A.sum(0)/W.sum(0)),*np.nanpercentile(x,[2.5,97.5]))),np.round(A.sum(0)/W.sum(0),2),"days",len(u))
