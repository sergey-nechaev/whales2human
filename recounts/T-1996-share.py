import sys; src=open(sys.argv[2]).read().split('S=run("as planned")')[0]; exec(src)
sh=lambda x:(x[:,2:]/x.sum(1,keepdims=True)); L={q:data[q][0] for q in data}
A={};B={};C={}
for q in data:
    for c,t in data[q][1].items(): A[q,c]=score(sh,sh(t),L,q).mean(); B[q,c]=score(idn,t,L,q).mean(); C[q,c]=score(REP["sorted"],np.sort(t,1),L,q).mean()
b=lambda D,ks:np.mean([np.mean([D[k] for k in ks if k[0]==q]) for q in data]); K=list(A); print("share of last",round(100*b(A,K),2),"ordered",round(100*b(B,K),2),[round(100*np.mean([A[k] for k in K if k[0]==q]),1) for q in data],"deletions share-ordered",round(100*min(b(A,[k for k in K if k!=x])-b(B,[k for k in K if k!=x]) for x in K),2),"groups better/worse",sum(A[k]>B[k]+1e-9 for k in K),sum(A[k]<B[k]-1e-9 for k in K)); print([(q,str(c),round(A[q,c],2),round(B[q,c],2)) for q,c in K if abs(A[q,c]-B[q,c])>.1])
for q in data: print(q,"train share quartiles",np.round(np.percentile(sh(L[q]),[25,50,75]),3))
# the plainest rule: one cut on the share, chosen on the training calls
a,b2=sh(L["BAL"])[:,0],sh(L["CAR"])[:,0]; cuts=np.arange(.2,.6,.001); acc=[((a>x).mean()+(b2<=x).mean())/2 for x in cuts]; x=cuts[int(np.argmax(acc))]
D={(q,c):((sh(t)[:,0]>x)==(q=="BAL")).mean() for q in data for c,t in data[q][1].items()}; print("one cut at",round(x,3),"balanced",round(100*b(D,K),2),[round(100*np.mean([D[k] for k in K if k[0]==q]),1) for q in data])
