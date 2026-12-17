"""How often does the new search look at a simulated (out-of-range) image? Same 640 starts as the tuning."""
import sys; sys.path[:0]=[".","scripts","local"]
from tunelib import *
S=[(v,s) for v in VS for s in ST[v]]; R=F.play(S,{}); A={}
for (v,s),r in zip(S,R):
    hi=2*G.center(v)+1; pos=[p[0] if isinstance(p[0],tuple) else p for p in r[4]]; k=sum(any(a<0 or a>=h for a,h in zip(q,hi)) for q in pos)
    A.setdefault(v,[]).append((r[0],r[1],k>0,k/len(pos),r[0] and k==0))
A=np.array([np.mean(np.array(x,float),0) for x in A.values()]); print('new search: success %.1f in %.1f | searches that used a simulated image %.1f%% | share of images %.1f%% | right without any simulated image %.1f%%'%(100*A[:,0].mean(),A[:,1].mean(),100*A[:,2].mean(),100*A[:,3].mean(),100*A[:,4].mean()))
T=np.mean([1-np.prod(2*G.center(v)+1)/np.prod(2*G.center(v)+5) for v in VS]); print('share of each training map that is simulated: %.0f%%'%(100*T))
