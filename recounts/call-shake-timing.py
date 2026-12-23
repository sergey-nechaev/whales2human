"""When does the tag start to shake around a call? python3 call-shake-timing.py DIR   (DIR/retagged.csv of S19A, DIR/S06/*prh10.mat). Needs NumPy, SciPy."""
import csv,math,sys
from collections import defaultdict
import numpy as np
from scipy.io import loadmat
from pathlib import Path
C=defaultdict(set)
for r in csv.DictReader(open(sys.argv[1]+"/retagged.csv",encoding="utf-8-sig")):
    try: t,n=float(r["TsTo"]),int(float(r["nClicks"]))
    except ValueError: continue
    if n>=2: C[r["Tag"].strip()].add((t,t+sum(float(r[f"ICI{k}"]) for k in range(1,min(n,41)))))
lag=np.arange(-30,31); tot=[]
print("change of A between samples / the tag's own level 1.5-3 s before, geometric mean over isolated calls; lag of 0.1 s from the first click")
for f in sorted(Path(sys.argv[1]+"/S06").glob("*prh10.mat")):
    tag="sw"+f.name[5:9]; c=sorted(C.get(tag,()))
    if len(c)<15: continue
    d=loadmat(f); L=np.log(np.sqrt((np.diff(d["A"],axis=0)**2).sum(1))+1e-6)
    ends=[-9]+[x[1] for x in c]; keep=[t for i,(t,e) in enumerate(c) if t-max(x[1] for x in c[:i] or [(-9,-9)])>3.2]
    R=[]
    for t in keep:
        i=int(t*10)
        if i>40 and i+40<len(L): v=L[i+lag]; R.append(v-v[:15].mean())
    m=np.nanmean(R,0); tot.append(m)
    print(tag,len(R)," ".join(f"{math.exp(m[k]):.2f}" for k in range(16,46,2)))
m=np.mean(tot,0); print("lag  ", " ".join(f"{lag[k]/10:+.1f}" for k in range(16,46,2))); print("all  "," ".join(f"{math.exp(m[k]):.2f}" for k in range(16,46,2)))
