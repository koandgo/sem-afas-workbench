import sys; sys.path[:0]=[".","scripts","local"]
from tunelib import *
S=[(v,s) for v in VS[::2] for s in ST[v][:2]]
for q in ({},dict(real=True,risk=2.0)):
    a=F.play(S,q); b=F.play(S,q); print(q,'same answer',sum(x[:4]==y[:4] for x,y in zip(a,b)),'same images',sum([p[0] for p in x[4]]==[p[0] for p in y[4]] for x,y in zip(a,b)),'of',len(S))
