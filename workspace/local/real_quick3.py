import sys; sys.path[:0]=[".","scripts","local"]
from arms import *
S=[(v,s) for v in VS for s in ST[v][:4]]; N=dict(real=True,risk=2.0,fall=.2); M=dict(measures=['lmin2_mean'])
for n,q in (('recorded, strict refusals',{**N,'limits':False}),('recorded, strict, risk .3',{**N,'limits':False,'risk':.3}),
  ('mean2, lmin level',{**N,**M,'level':'lmin'}),('mean2, lift 0',{**N,**M,'level':'train'}),('mean2, lift 3',{**N,**M,'level':'train','lift':3.}),('mean2, lift 9',{**N,**M,'level':'train','lift':9.}),
  ('mean2, lmin level, strict',{**N,**M,'level':'lmin','limits':False}),('mean2, lmin level, fall .4',{**N,**M,'level':'lmin','fall':.4}),('var, lmin level',{**N,'measures':['lmin2_var'],'level':'lmin'})):
    score(n,q,S,save=False)
