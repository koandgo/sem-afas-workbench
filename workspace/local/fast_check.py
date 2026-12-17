import sys,time,json; sys.path[:0]=[".","scripts","local"]
import numpy as np, torch
from baselines import fast_search as F, landscape_bo as L, guided_search as G
S=[(v,tuple(a)) for v,a in G.stratified_sets(12)['tune']][::8]; print(len(S),'starts on',F.DEV)
for q in ({},{'sides':'axis'}):
    t=time.time(); f=F.play(S,q); tf=time.time()-t; t=time.time(); c=[L.Run(v,a,25,q) for v,a in S]; tc=time.time()-t
    print(q,'same answer',np.mean([tuple(r.final)==x[3] for r,x in zip(c,f)]),'same images',np.mean([r.steps==x[1] for r,x in zip(c,f)]),'right',np.mean([r.ok for r in c]),np.mean([x[0] for x in f]),'images',np.mean([r.steps for r in c]),np.mean([x[1] for x in f]),f'{1000*tf/len(S):.0f} ms vs {1000*tc/len(S):.0f} ms','GPU MB',round(torch.cuda.max_memory_allocated()/1e6))
