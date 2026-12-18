import sys,importlib.util; sys.path[:0]=[".","scripts","local"]
from tunelib import *
sp=importlib.util.spec_from_file_location('old',sys.argv[1]+'/fast_search_before.py'); O=importlib.util.module_from_spec(sp); sp.loader.exec_module(O)
S=[(v,s) for v in VS[::2] for s in ST[v][:2]]
a=O.play(S,{}); a2=O.play(S,{}); b=F.play(S,{})
def same(a,b): return dict(answer=sum(x[3]==y[3] and x[1]==y[1] for x,y in zip(a,b)),images=sum([p[0] for p in x[4]]==[p[0] for p in y[4]] for x,y in zip(a,b)),exact=sum(x[4]==y[4] for x,y in zip(a,b)),odds=max(abs(p[2]-q[2]) for x,y in zip(a,b) for p,q in zip(x[4],y[4]) if p[0]==q[0]))
print('old vs old',same(a,a2)); print('old vs new',same(a,b),'of',len(S))
