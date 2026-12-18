"""On each sample's full grid: which settings score higher than all their neighbours? Is the expert's setting the only one?"""
import sys; sys.path[:0]=[".","scripts","local"]
import numpy as np
from itertools import product
from baselines import guided_search as G
D6=[d for d in product((-1,0,1),repeat=3) if sum(map(abs,d))==1]; D26=[d for d in product((-1,0,1),repeat=3) if any(d)]
def peaks(f,D):
    g=np.pad(f,1,constant_values=-np.inf); n=f.shape; return [p for p in np.ndindex(*n) if all(f[p]>=g[tuple(np.add(p,d)+1)] for d in D)]
tot=dict(real6=[],real26=[],all6=[],all26=[]); gap=[]; other=[]
for v in sorted(G.difficulty()):
    t=G.table(v); c=G.center(v); m=int(t['margin']); f=np.log(np.asarray(t['measure__lmin'],float)+1e-12); assert f.shape[0]==2*c[0]+1+2*m
    real=f[m:-m,m:-m,m:-m]; best=tuple(int(x) for x in c)
    for k,a,D,o in (('real6',real,D6,0),('real26',real,D26,0),('all6',f,D6,m),('all26',f,D26,m)):
        P=[tuple(int(x)-o for x in p) for p in peaks(a,D)]; tot[k].append((v,best in P,len(P)-(best in P)))
        if k=='all6': other+= [(v,tuple(int(x) for x in np.subtract(p,best))) for p in P if p!=best]
    z=f[tuple(c+m)]; gap.append((v,z-max(f[tuple(c+m+np.array(d))] for d in D6)))
for k,x in tot.items(): print(k,'expert setting is a peak on',sum(q[1] for q in x),'of 40; samples with other peaks',sum(q[2]>0 for q in x),'; other peaks in total',sum(q[2] for q in x))
print('other peaks (6 neighbours, incl. made-up edge):',other[:30])
g=np.array([x[1] for x in gap]); print('best beats its closest neighbour by %: ',np.round(100*(np.exp(np.percentile(g,[0,10,25,50,75,100]))-1),1)); print('smallest:',sorted((round(100*(np.exp(x)-1),1),v) for v,x in gap)[:10])
from collections import Counter
for D,name in ((D6,'6 neighbours'),(D26,'all 26')):
    far=[]; 
    for v in sorted(G.difficulty()):
        t=G.table(v); c=G.center(v); m=int(t['margin']); f=np.log(np.asarray(t['measure__lmin'],float)+1e-12)[m:-m,m:-m,m:-m]; b=tuple(int(x) for x in c)
        far+=[(int(np.abs(np.subtract(p,b)).max()),float(np.exp(f[p]-f[b])),v) for p in peaks(f,D) if p!=b]
    print(name,'false peaks by distance (worst knob):',dict(sorted(Counter(q[0] for q in far).items())),'| score vs the best, median',round(np.median([q[1] for q in far]),2),'max',round(max(q[1] for q in far),2),'| samples with one within 2 steps:',sorted({q[2] for q in far if q[0]<=2}),'| scoring over half the best:',[(q[2],q[0],round(q[1],2)) for q in far if q[1]>.5])
