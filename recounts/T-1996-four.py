import csv,sys,datetime,collections,itertools
import numpy as np
from math import comb
R=list(csv.DictReader(open(sys.argv[1],encoding="utf-8-sig"))); print(list(R[0])[:14],len(R)); low={k.lower():k for k in R[0]}
rng=np.random.default_rng(1)
def date(s): 
    m,d,y=s.split("/"); y=int(y); return datetime.date(y if y>99 else (1900+y if y>30 else 2000+y),int(m),int(d))
reg=low.get("region") or [k for k in R[0] if set(r[k] for r in R)>={"BAL","CAR"}][0]
g=low["grpvar"]; dk=low["date"]; nk=low["nclicks"]; I=[low[f"ici{i}"] for i in(1,2,3)]
data={}
for q in("BAL","CAR"):
    X=[r for r in R if r[reg]==q]; par={}
    def f(a):
        par.setdefault(a,a)
        while par[a]!=a: par[a]=par[par[a]]; a=par[a]
        return a
    for r in X: par[f(("g",r[g]))]=f(("d",date(r[dk])))
    first={}
    for r in X: c=f(("d",date(r[dk]))); first[c]=min(first.get(c,date(r[dk])),date(r[dk]))
    F=collections.defaultdict(list)
    for r in X:
        if float(r[nk])==4: F[first[f(("d",date(r[dk])))]].append([float(r[i]) for i in I])
    lim=2004 if q=="BAL" else 2009
    tr=np.array([v for c,l in F.items() if c.year<=lim for v in l]); te={c:np.array(l) for c,l in F.items() if c.year>lim and not(q=="CAR" and 2014<=c.year<=2016) and len(l)>=5}
    data[q]=(tr,te); print(q,len(X),"train",len(tr),sum(c.year<=lim for c in F),"test",sum(map(len,te.values())),len(te))
def score(rep,T,L,own):
    def d(A): 
        D=np.sort(np.abs(T[:,None]-A[None]).sum(2),1); return np.round(D[:,int(np.ceil(len(A)/20))-1],9)
    a,b=d(rep(L[own])),d(rep(L["CAR" if own=="BAL" else "BAL"])); return (a<b)+.5*(a==b)
idn=lambda x:x
REP={"ordered":idn,"sorted":lambda x:np.sort(x,1),"sum":lambda x:x.sum(1,keepdims=True),"g1":lambda x:x[:,:1],"g2":lambda x:x[:,1:2],"g3":lambda x:x[:,2:]}
def run(label,ch=idn,data=data):
    L={q:ch(data[q][0]) for q in data}; S={k:{} for k in [*REP,"perm","rev"]}
    for q in data:
        for c,t in data[q][1].items():
            t=ch(t)
            for k,rp in REP.items(): S[k][q,c]=score(rp,rp(t),L,q).mean()
            S["perm"][q,c]=np.mean([score(idn,t[:,p],L,q).mean() for p in itertools.permutations(range(3))]); S["rev"][q,c]=score(idn,t[:,::-1],L,q).mean()
    keys=list(S["ordered"]); m=lambda k,ks: np.mean([np.mean([S[k][x] for x in ks if x[0]==q]) for q in data])
    A={k:m(k,keys) for k in S}; gain=lambda ks: m("ordered",ks)-max(.5,*[m(k,ks) for k in REP if k!="ordered"]); de=[gain([x for x in keys if x!=y]) for y in keys]
    w=[S["ordered"][x]-S["sorted"][x] for x in keys]; up=sum(v>1e-12 for v in w); n=sum(abs(v)>1e-12 for v in w)
    print(f"{label:38s}"," ".join(f"{k} {100*v:.2f}" for k,v in A.items()),f"gain {100*gain(keys):.2f} del {100*min(de):.2f}..{100*max(de):.2f} wins {up}/{n} tail {sum(comb(n,i) for i in range(up,n+1))/2**n:.4f}","BAL/CAR",*[f"{100*np.mean([S['ordered'][x] for x in keys if x[0]==q]):.1f}/{100*np.mean([S['g3'][x] for x in keys if x[0]==q]):.1f}" for q in data])
    return S
S=run("as planned")
for s in (.001,.002,.005,.01,.02): run(f"all gaps rounded to {1000*s:.0f} ms",lambda x,s=s:np.round(np.round(x/s)*s,6))
j=lambda x:x+rng.uniform(-.0005,.0005,x.shape); run("half a ms of noise on all gaps",j)
run("shares of the duration",lambda x:x/x.sum(1,keepdims=True)); run("ratios to CAR... log gaps",np.log)
for q in data:
    for w,X in (("train",data[q][0]),("test",np.vstack(list(data[q][1].values())))): print(q,w,"median gaps",np.round(np.median(X,0),3),"spread",np.round(np.percentile(X,75,0)-np.percentile(X,25,0),3),"on ms grid",round(np.mean(np.abs(X*1000-np.round(X*1000)).max(1)<1e-6),2))
print("groups CAR:",[(str(c),len(data['CAR'][1][c]),round(S['ordered']['CAR',c],2),round(S['g3']['CAR',c],2)) for c in sorted(data['CAR'][1])]); print("BAL:",[(str(c),len(data['BAL'][1][c]),round(S['ordered']['BAL',c],2),round(S['g3']['BAL',c],2)) for c in sorted(data['BAL'][1])])
rev={q:(data[q][0],data[q][1]) for q in data}
# train size: BAL library cut to CAR's size, 20 draws
for z in range(3): run("BAL library of 205 calls",data={"BAL":(data["BAL"][0][rng.choice(390,205,False)],data["BAL"][1]),"CAR":data["CAR"]})
# halves of BAL library by component not available here
