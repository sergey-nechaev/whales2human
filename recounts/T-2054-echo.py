import sys, math, collections
from pathlib import Path
import numpy as np, soundfile, xlrd
from scipy.signal import butter, sosfiltfilt
from scipy.stats import fisher_exact
D=Path(sys.argv[1])
CL=[("sw140a",i) for i in(2,3,15,16)]+[("sw140b",i) for i in(11,12,13,14,19,21,25,26,27)]+[("sw143a",i) for i in range(1,10)]
DOUBT={("sw140b",27),("sw143a",8)}
def load(c):
    x,fs=soundfile.read(D/f"{c[0]}_Coda_{c[1]}.flac"); assert fs==60000
    y=sosfiltfilt(butter(4,[5000,14000],"bandpass",fs=fs,output="sos"),x)
    s=xlrd.open_workbook(D/f"{c[0]}_Coda_{c[1]}.xls").sheet_by_index(0); h=[str(v).strip() for v in s.row_values(0)]
    f,k=h.index("Focal"),h.index("ToA [sec]"); R=[]
    for i in range(1,s.nrows):
        r=s.row_values(i); m=[v for v in r[k:] if isinstance(v,float) and v>0]
        if m: R.append((r[f]==1.0,m))
    return y,len(x)/fs,R
def rows(A,phase=0,last=60,first=14):
    y,dur,R=A; n=(len(y)-phase)//30
    e=np.log10(np.sqrt((y[phase:phase+n*30].reshape(n,30)**2).mean(1))+1e-7)
    def snap(t):
        b=int((t*60000-phase)//30); lo=max(0,b-24); return lo+int(np.argmax(e[lo:b+25]))
    S=[[snap(t) for t in m] for _,m in R]; allb=np.array(sorted(b for s in S for b in s)); out=[]
    for (own,m),s in zip(R,S):
        if not own or len(m)<3 or m[-1]>dur-.4: continue
        W=np.full((len(s),800),np.nan)
        for i,b in enumerate(s):
            g=e[b:b+800]; W[i,:len(g)]=g
            for o in allb[(allb>=b+60)&(allb<=b+800)]-b: W[i,max(0,o-first):o+last+1]=np.nan
        with np.errstate(all="ignore"):
            import warnings; warnings.simplefilter("ignore"); r=np.nanmedian(W,0); r=r-np.nanmedian(r[400:])
        r=np.where(np.isfinite(r),np.clip(r,-1,2),0)
        c=np.full(800,-9.)
        for b in range(40,781): c[b]=r[b:b+3].mean()-np.median(r[b-20:b-5])
        out.append((m[0],m[4]-m[0] if len(m)>=5 else None,c[40:781]))
    out.sort(key=lambda q:q[0]); return out
def path(C,st):
    v=C[0].copy(); back=[]
    for i in range(1,len(C)):
        k=int(2.5*max(st[i]-st[i-1],.5)/.385)+1; N=len(v); k=min(k,N-1)
        P=np.pad(v,k,constant_values=-np.inf); w=np.lib.stride_tricks.sliding_window_view(P,2*k+1); j=w.argmax(1); back.append(np.arange(N)+j-k); v=w[np.arange(N),j]+C[i]
    q=[int(v.argmax())]
    for b in back[::-1]: q.append(int(b[q[-1]]))
    return v.max()/len(C),q[::-1]
def judge(rw,seed=1,copies=100):
    J=[]
    for t,sp,_ in rw:
        if sp is None: continue
        w=[q for q in rw if t-30<=q[0]<=t+60]; st=[q[0] for q in w]; C=[q[2] for q in w]; late=[i for i,q in enumerate(w) if 10<=q[0]-t<=60]
        j=dict(t=t,fast=sp<.5,out=None,why="")
        J.append(j)
        if len(w)<4 or not late: j["why"]="few calls"; continue
        m,p=path(C,st); j["m"]=m
        if m<.7: j["why"]="weak"; continue
        rng=np.random.default_rng(seed); best=max(path([np.roll(c,rng.integers(0,741)) for c in C],st)[0] for _ in range(copies)); j["null"]=best
        if m<=best: j["why"]="chance"; continue
        z=[(40+b)*.5*.77 for b in p]; i=st.index(t); a=z[i]; b=z[late[-1]]
        if a<15: j["why"]="shallow"; continue
        j.update(z0=a,z1=b,rate=(b-a)/(st[late[-1]]-t),out=(b-a)/(st[late[-1]]-t)>=.5)
    return J
def first(J): return next((j for j in J if j["out"] is not None),None)
def trips(F):
    T=[]; own={}
    for tag in("sw140a","sw140b","sw143a"):
        last=None
        for c in sorted(k for k in F if k[0]==tag):
            j=F[c]
            if last:
                l,lj,li=last
                if (j["fast"],j["out"])==(lj["fast"],lj["out"]) and ((j["out"] and j["z0"]>=lj["zlast"]-20) or (not j["out"] and c[1]-l[1]==1)): own[c]=li; last=(c,j,li); continue
            T.append((c,j)); own[c]=len(T)-1; last=(c,j,own[c])
    drop=set()
    for a,b in((("sw140a",15),("sw140b",19)),(("sw140a",16),("sw140b",21))):
        if a in F and b in F and (F[a]["fast"],F[a]["out"])==(F[b]["fast"],F[b]["out"]) and own[a]!=own[b]: drop.add(own[b])
    return [x for i,x in enumerate(T) if i not in drop]
def tell(T):
    f=[j["out"] for _,j in T if j["fast"]]; s=[j["out"] for _,j in T if not j["fast"]]
    p=fisher_exact([[sum(f),len(f)-sum(f)],[sum(s),len(s)-sum(s)]],alternative="greater")[1] if f and s else 1
    return f"{sum(f)}/{len(f)} vs {sum(s)}/{len(s)} p {p:.4f}"
def clip(A,seed=1,copies=100,**k):
    J=judge(rows(A,**k),seed,copies); j=first(J)
    if j: 
        r=[q for q in J if q["out"] is not None]; j["zlast"]=r[-1]["z1"]
    return J,j
if __name__=="__main__":
    F={}
    for c in CL:
        J,j=clip(load(c)); n=collections.Counter(("fast " if q["fast"] else "slower ")+("deeper" if q["out"] else q["why"] or "not deeper") for q in J)
        print(c[0],c[1],dict(n)); 
        if j: print("     first read: fast",j["fast"],"%.0f -> %.0f m, %.2f m/s, contrast %.2f null %.2f"%(j["z0"],j["z1"],j["rate"],j["m"],j["null"]),"DEEPER" if j["out"] else "not"); F[c]=j
    print("main",tell(trips({c:j for c,j in F.items() if c not in DOUBT})),"| with doubtful clips",tell(trips(F)))
