import sys,importlib.util; sys.path[:0]=[".","scripts","local"]
from tunelib import *
sp=importlib.util.spec_from_file_location('old',sys.argv[1]+'/fast_search_before.py'); O=importlib.util.module_from_spec(sp); sp.loader.exec_module(O)
S=[(v,s) for v in VS for s in ST[v][:2]]
a=O.play(S,{}); b=F.play(S,{}); print('unchanged with real off:',sum(x[:4]==y[:4] and x[4]==y[4] for x,y in zip(a,b)),'of',len(S))
r=F.play(S,dict(real=True,risk=2.0)); n=[]
for (v,s),x in zip(S,r):
    hi=2*G.center(v)+1; out=[p for p in x[4] if any(q<0 or q>=h for q,h in zip(p[0],hi))]; n.append((len(out),x[5])); assert len(set(p[0] for p in x[4]))==len(x[4]),'asked twice'; assert all(0<=q<h for q,h in zip(x[3],hi)) or not x[0]; assert tuple(x[3]) not in {p[0] for p in out}
print('refusals counted right:',all(i==j for i,j in n),'total refusals',sum(j for _,j in n),'images',sum(x[1] for x in r),'right',sum(x[0] for x in r),'of',len(S))
