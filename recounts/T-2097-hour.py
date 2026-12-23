import csv,sys,numpy as np
M=("course","depth","vertical_speed","pace")
def load(p):
    r=[x for x in csv.DictReader(open(p)) if int(x["whales"])>1]
    g=lambda k:np.array([float(x[k] or "nan") for x in r]); t=lambda k:np.array([x[k] for x in r])
    return dict(y=np.stack([g(m) for m in M],1),h=g("hour"),b=g("bearing"),r=g("range"),s=t("station"),f=t("recording"),d=t("station_day"),w=g("whale").astype(int),nw=[set(map(int,x["not_with"].split())) for x in r])
def pairs(D,other,slack=0,dist=None):
    n=len(D["h"]); gap=abs(D["h"][:,None]-D["h"]); turn=abs((D["b"][:,None]-D["b"]+180)%360-180)
    z=D["r"]*np.exp(1j*np.radians(D["b"])); far=abs(z[:,None]-z)
    ok=(D["s"][:,None]==D["s"])&(turn>=15)
    if other: ok&=far>=7200*np.maximum(gap,1/3)+slack
    if dist: ok&=(far>=dist[0])&(far<dist[1])
    same=D["f"][:,None]==D["f"]
    for i,q in enumerate(D["nw"]):
        if q: same[i]&=~np.isin(D["w"],list(q))
    return {"same":ok&same,"hour":ok&(gap>=.2)&(gap<=1.5),"six":ok&(gap>=1.5)&(gap<=6),"far":ok&(gap>=72)},np.cos(np.radians(D["b"][:,None]-D["b"]))
def vals(D,K,C,q,norm=False):
    y=D["y"][:,q]; k=K&np.isfinite(y)[:,None]&np.isfinite(y)[None]; i=np.flatnonzero(k.any(1)); m=k[i].sum(1)
    c=C[i] if q==0 else np.ones((len(i),len(y))); yy=np.nan_to_num(y)
    num=(k[i]*c*yy[None]).sum(1)*y[i]/m; den=(k[i]*c*c).sum(1)/m
    sq=(k[i]*c*c*(yy[None]**2+y[i][:,None]**2)/2).sum(1)/m
    return D["d"][i],num,sq if norm else den
def day(d,num,den):
    u,j=np.unique(d,return_inverse=True); c=np.bincount(j); return u,np.bincount(j,num)/np.sqrt(c),np.bincount(j,den)/np.sqrt(c),c
def ci(a,b,R=4000):
    r=np.random.default_rng(1); i=r.integers(0,len(a),(R,len(a))); x=a[i].sum(1)/b[i].sum(1); return a.sum()/b.sum(),*np.percentile(x,[2.5,97.5])
def diff(D,P,C,q):
    a=day(*vals(D,P["same"],C,q)); b=day(*vals(D,P["hour"],C,q)); u,i,j=np.intersect1d(a[0],b[0],return_indices=True)
    p=a[1][i]/a[2][i]-b[1][j]/b[2][j]
    w=np.sqrt(a[3][i])*np.minimum(a[2][i]/np.sqrt(a[3][i]),b[2][j]/np.sqrt(b[3][j])); return dict(zip(u,zip(w*p,w)))
F=lambda x:"%+.3f (%+.3f %+.3f)"%x
def pooled(sets):   # each measure weighted average, then mean of four; days redrawn jointly
    days=sorted({(k,d) for k,s in enumerate(sets) for m in s for d in m}); A=np.zeros((len(days),4));W=A.copy()
    for n,(k,d) in enumerate(days):
        for q in range(4):
            if d in sets[k][q]: A[n,q],W[n,q]=sets[k][q][d]
    r=np.random.default_rng(2); i=r.integers(0,len(days),(20000,len(days))); x=np.nanmean(A[i].sum(1)/W[i].sum(1),1); e=(A.sum(0)/W.sum(0))
    return "%s  each %s  days %d  share<=0 %.4f"%(F((e.mean(),*np.nanpercentile(x,[2.5,97.5]))),np.round(e,3),len(days),(x<=0).mean())
if __name__=="__main__":
    h=sys.argv[1]; T={n:load(f"{h}/{n}-whales.csv") for n in("test","development")}; S={}
    for n,D in T.items():
        for o in(0,1):
            P,C=pairs(D,o); print("##",n,"certain strangers" if o else "all partners")
            for q,m in enumerate(M):
                for l in P:
                    v=vals(D,P[l],C,q)
                    if len(v[0])<20: continue
                    a=day(*v); z=day(*vals(D,P[l],C,q,True)); print("%-15s%-5s %s  n %d days %d | as a correlation %s"%(m,l,F(ci(a[1],a[2])),len(v[0]),len(a[0]),F(ci(z[1],z[2]))))
            S[n,o]=[diff(D,P,C,q) for q in range(4)]
            print("  pooled same less hour",pooled([S[n,o]]))
    for o in(0,1): print("both seasons sets, strangers=%d"%o,pooled([S["test",o],S["development",o]]))
    print("## slack / distance, test")
    for sl in(1000,2000):
        P,C=pairs(T["test"],1,sl)
        for q,m in enumerate(M):
            v=vals(T["test"],P["hour"],C,q); a=day(*v); print(sl,m,F(ci(a[1],a[2])),len(v[0]),len(a[0]))
    for dist in((2400,5000),(5000,10000)):
        for n in T:
            P,C=pairs(T[n],1,0,dist); print(dist,n,"pooled",pooled([[diff(T[n],P,C,q) for q in range(4)]]))
