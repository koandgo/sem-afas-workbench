"""Wrong early stops on the tuning samples: was the right setting already imaged, and did it score higher?"""
import sys,json,pickle; sys.path[:0]=[".","scripts","local"]
import numpy as np
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from baselines import guided_search as G, landscape_bo as L
def one(a):
    v,at=a; r=L.Run(v,at,25,{}); c=r.c; s=G.table(v)['measure__lmin']; n,q,im,p=r.trace[-1]
    m=int(G.table(v)['margin']); val=lambda x: float(np.log(r.ep.value('measure__lmin',x)+1e-12)) if 0 else None
    f=L._landscape(v,'lmin'); z=lambda x:float(f[tuple(np.subtract(x,c)+L.FAR)])
    best=max(r.images,key=z)
    return v,r.ok,n,tuple(int(i) for i in np.subtract(q,c)),p,c in r.images,best==tuple(q),z(q),[sum(tuple(np.add(q,d)) in r.images for d in L.STEPS if abs(d).sum()==1)][0]
if __name__=="__main__":
    S=[(v,tuple(a)) for v,a in G.stratified_sets(36)['tune']]
    with ProcessPoolExecutor(6) as pool: R=list(pool.map(one,S,chunksize=6))
    pickle.dump(R,open('outputs/claude_agents/weak_b.pkl','wb'))
    print(len(R),'starts, right',round(100*np.mean([r[1] for r in R]),1),'images',round(np.mean([r[2] for r in R]),1))
    W=[r for r in R if not r[1] and r[2]<24]; print('wrong early stops',len(W),Counter(r[0] for r in W))
    print('right setting already imaged:',sum(r[5] for r in W),'| answer was the top score seen:',sum(r[6] for r in W),'| neighbours of the answer imaged (of 6):',Counter(r[8] for r in W))
    print('score gap to the right setting (log):',np.round(np.percentile([-r[7] for r in W],[10,25,50,75,90]),3))
    L8=[r for r in R if not r[1] and r[2]>=24]; print('wrong at the limit',len(L8),Counter(r[0] for r in L8),'right imaged',sum(r[5] for r in L8),'answer top',sum(r[6] for r in L8))
