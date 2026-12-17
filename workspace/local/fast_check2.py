import sys,time; sys.path[:0]=[".","scripts","local"]
import numpy as np
from collections import Counter
from baselines import fast_search as F, landscape_bo as L, guided_search as G
S=[(v,tuple(a)) for v,a in G.stratified_sets(12)['tune']][::8]; C=[L.Run(v,a,25,{'stop':2}) for v,a in S]
for name,keep,g in (('fast',dict(F.KEEP),3000),('original limits',{4:200000,8:50000,14:20000},4000)):
    F.KEEP.clear(); F.KEEP.update(keep); f=F.play(S,{'stop':2,'guesses':g},batch=6); first=[]
    for r,x in zip(C,f):
        a=r.images; b=[q[0] for q in x[4]]; first.append(next((i+1 for i,(m,n) in enumerate(zip(a,b)) if tuple(m)!=tuple(n)),99))
    pd=[abs(r.trace[i][3]-x[4][i][2]) for r,x,k in zip(C,f,first) for i in range(min(k-1,len(r.trace),len(x[4])))]
    print(name,'first different image:',sorted(Counter(first).items()),'| certainty difference before that: max %.4f'%max(pd))
