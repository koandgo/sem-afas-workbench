"""Round 4: offset-proof climb scores. field(v, name, mode) with mode plain | gain | both (outputs/model_search/perturbed)."""
import sys; sys.path[:0]=[".","local"]
from functools import lru_cache
import numpy as np, ms_finish as M, ms_round2 as R2, ms_signals as S
from ms_search import starts
LOGN=np.log(388**2)
@lru_cache(maxsize=None)
def parts(v,mode):
    if mode=="plain":
        F=S.phi(v,"in")[...,:137]; s=R2.base(v,"lmin1.5")+R2.base(v,"hmin2")
    else:
        z=np.load(f"outputs/model_search/perturbed/{v}.npz"); F=z[mode+"_F"]; s=np.log(np.maximum(z[mode+"_lmin1.5"],1e-12))+np.log(np.maximum(z[mode+"_hmin2"],1e-12))
    n=F[...,135]+F[...,136]-LOGN; ring=lambda a,b:np.log(np.exp(F[...,a:b]).mean(-1))+n
    return dict(s=s,noise=n,low=ring(0,5),mid=ring(5,10),var=F[...,133]+2*np.log(F[...,134]*255),mean2=2*np.log(F[...,134]*255),none=0*n)
def field(v,name,mode="plain"): p=parts(v,mode); return p["s"]-2*p[name]
def table(name,mode,split="choose"):
    D=starts(split,999); M.field=lambda v,n: field(v,n,mode); return D,M.per(D,lambda v,k,a:R2.go(v,a,name))
if __name__=="__main__":
    for name in ("mean2","noise","low","mid","var"):
        D,t=table(name,"plain"); print(f"{name:6s} choosing days, unaltered images  {M.show(t)} | low "+" ".join(f"{v[4:]}:{a:.0f}" for v,a in zip(D,t[:,0]) if a<80),flush=True)
