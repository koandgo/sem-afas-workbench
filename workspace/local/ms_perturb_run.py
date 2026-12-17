"""Finalists on images whose brightness and contrast were changed at random, one change per image. Training images are untouched.
Trained search: brightness out only (the in version also needs raw lmin2, which was not re-measured)."""
import sys; sys.path[:0]=[".","local"]
from functools import lru_cache
import numpy as np, ms_signals as S, ms_search as m, ms_finish as M, ms_round2 as R2
from ms_search import starts
@lru_cache(maxsize=None)
def Z(v):
    with np.load(f"outputs/model_search/perturbed/{v}.npz") as z: return {k:z[k] for k in z.files}
def gpu():
    m.perturb=lambda F,p:{v:Z(v)[p["perturb"]+"_F"][...,S.STRICT]@M0["sig"].w for v in F}
    build=m.build; M0={}
    def keep(t,p): r=build(t,p); M0["sig"]=r["sig"]; return r
    m.build=keep
    for mode in ("gain","both"): m.run(f"final_out_{mode}",split="all",starts=999,images=5,temper=1.,ridge=.3,perturb=mode)
def score():
    D=starts("all",999)
    a=max(abs(np.log(Z(v)["plain_lmin1.5"])-R2.base(v,"lmin1.5")).max() for v in D); print("re-measured unchanged images differ from the bank by at most",f"{a:.1e}")
    for mode in ("plain","gain","both"):
        @lru_cache(maxsize=None)
        def field(v,name,mode=mode):
            z=Z(v); s=np.log(np.maximum(z[mode+"_lmin1.5"],1e-12))+np.log(np.maximum(z[mode+"_hmin2"],1e-12)); mean=R2.base(v,"mean") if mode=="plain" else np.log(z[mode+"_F"][...,134]*255); return s-4*mean if name=="out" else s
        M.field=field
        for b in ("out","in"): print(f"{mode:6s} climb, brightness {b:3s} {M.show(M.per(D,lambda v,k,x:R2.go(v,x,b)))}",flush=True)
        r={"plain":"final_out","gain":"final_out_gain","both":"final_out_both"}[mode]
        if (m.OUT/f"{r}.jsonl").is_file(): Q=M.load(r); print(f"{mode:6s} search 4 + climb, out {M.show(M.per(D,lambda v,k,x:M.after_search(Q[v,k],.5,'out',cap=4)))}",flush=True)
if __name__=="__main__": gpu() if sys.argv[1]=="gpu" else score()
