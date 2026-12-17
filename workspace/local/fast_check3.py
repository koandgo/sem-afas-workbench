import sys,time; sys.path[:0]=[".","scripts","local"]
import numpy as np
from baselines import fast_search as F, guided_search as G
S=[(v,tuple(a)) for v,a in G.stratified_sets(18)['tune']]
for name,keep,g,b in (('original limits',{4:200000,8:50000,14:20000},4000,12),('keep more',{5:500000,9:200000,14:80000},4000,12),('keep more, more guesses',{5:500000,9:200000,14:80000},12000,12)):
    F.KEEP.clear(); F.KEEP.update(keep)
    for q in ({},{'sides':'axis'}):
        t=time.time(); f=F.play(S,{**q,'guesses':g},batch=b); print(name,q,f"{100*np.mean([x[0] for x in f]):.1f}% in {np.mean([x[1] for x in f]):.1f}, left area {100*np.mean([x[2]=='left_area' for x in f]):.1f}%, {1000*(time.time()-t)/len(S):.0f} ms each",flush=True)
