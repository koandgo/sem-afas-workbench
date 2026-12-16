"""Where do the searches on the weakest samples end, and how sure were they? (from the saved full-benchmark traces)"""
import sys,json,pickle,glob; sys.path[:0]=[".","scripts","local"]
import numpy as np
from collections import Counter
from baselines import guided_search as G, landscape_bo as L
S=json.load(open('outputs/claude_agents/sets.json')); tune={v for v,_ in S['tune']}; test={v for v,_ in S['test']}
def stop(run,tau,cap):
    for n,q,im,p in run[2]:
        if n>=6 and im and p>=tau or n>=cap-1: return n,tuple(q),p,n<cap-1
    n,q,im,p=run[2][-1]; return n,tuple(q),p,False
rows=[]
for f in sorted(glob.glob('outputs/baselines/landscape_bo/vol_*.pkl')):
    d=pickle.load(open(f,'rb')); c=tuple(d['c']); v=d['v']
    r=[stop(x[1],.8,25) for x in d['rows']]; early=[q for q in r if q[3]]; wrong=[q for q in early if q[1]!=c]
    lm=L._landscape(v,'lmin'); at=np.unravel_index(int(lm.argmax()),lm.shape)
    where=Counter(tuple(int(a) for a in np.subtract(q[1],c)) for q in wrong).most_common(3)
    rows.append((np.mean([q[1]==c for q in r]),v,'tune' if v in tune else 'test',len(r),np.mean([bool(q[3]) for q in r]),1-len(wrong)/max(len(early),1),np.mean([q[2] for q in early]),tuple(int(a)-L.FAR for a in at),float(lm.max()),where))
for r in sorted(rows)[:16]: print(f"{r[1]} {r[2]} n={r[3]} right {100*r[0]:.0f}% | stopped early {100*r[4]:.0f}%, right when it did {100*r[5]:.0f}% at mean certainty {100*r[6]:.0f}% | signal peak at {r[7]} (+{r[8]:.3f}) | wrong answers {r[9]}")
for part in ('tune','test'):
    q=[r for r in rows if r[2]==part]; print(part,'all: right when stopped early',round(100*np.mean([r[5] for r in q]),1),'mean certainty',round(100*np.mean([r[6] for r in q]),1))
