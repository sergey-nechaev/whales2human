import sys
from concurrent.futures import ProcessPoolExecutor
sys.argv=[sys.argv[0],sys.argv[1]]
src=open(__file__.replace("vary","echo")).read().split('if __name__')[0]; exec(src)
def work(c):
    A=load(c); out={}
    for kind,v in [("last",l) for l in range(50,71)]+[("phase60",p) for p in range(0,30,2)]+[("phase59",p) for p in range(0,30,2)]+[("seed60",s) for s in range(1,21)]+[("seed59",s) for s in range(1,21)]:
        k=dict(last=60) if "60" in kind else dict(last=59) if "59" in kind else dict(last=v); seed=1
        if kind.startswith("phase"): k["phase"]=v
        if kind.startswith("seed"): seed=v
        J,j=clip(A,seed,**k); f=J[0] if J else {}
        out[kind,v]=(j,)
    return c,out
if __name__=="__main__":
    use=[c for c in CL if c not in DOUBT]
    with ProcessPoolExecutor(6) as ex: R=dict(ex.map(work,use))
    import collections
    keys=list(next(iter(R.values())))
    for kind in ("last","phase60","phase59","seed60","seed59"):
        print(kind); tot=collections.Counter()
        for k in [q for q in keys if q[0]==kind]:
            F={c:R[c][k][0] for c in use if R[c][k][0]}; s=tell(trips(F)); tot[s]+=1; d=F.get(("sw140a",16))
            print("  ",k[1],s,"| 140a_16",f"t {d['t']:.0f} fast {d['fast']} out {d['out']} {d['z0']:.0f}->{d['z1']:.0f} rate {d['rate']:.2f} m {d['m']:.2f} null {d['null']:.2f}" if d else "unread")
        print("  =",dict(tot))
