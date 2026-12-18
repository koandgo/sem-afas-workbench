import sys; sys.path[:0]=[".","scripts","local"]
from arms import *
S=[(v,s) for v in VS for s in ST[v][:4]]; N=dict(risk=2.0)
for n,q in (('current',{}),('sim maps + refusals',{'refuse':True,**N}),('recorded maps, no refusals',{'real_maps':True}),('recorded both',{'real':True,**N}),('both, risk .05',{'real':True}),('both, risk .3',{'real':True,'risk':.3}),
  ('both, fall .1',{'real':True,'fall':.1,**N}),('both, fall .2',{'real':True,'fall':.2,**N}),('both, fall .4',{'real':True,'fall':.4,**N}),('both, fall .2 gap .1',{'real':True,'fall':.2,'gap':.1,**N})):
    score(n,q,S,save=False)
