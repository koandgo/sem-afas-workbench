"""Round 3 scoring, choosing days, 24 starts per sample: how many search images before the climb, and which search settings.
Every row goes into variants.csv."""
import sys,csv,time; sys.path[:0]=[".","local"]
from pathlib import Path
import numpy as np, ms_finish as M, ms_round2 as R2
from ms_search import starts
B="lmin1.5/mean2+hmin2/mean2"; rng=np.random.default_rng(0)
def main(names,n=24,split="choose",score=B,caps=(2,3,4,5,6,8),log=True):
    D=starts(split,n); base=M.per(D,lambda v,k,a:R2.go(v,a,score)); print(f"{sum(map(len,D.values()))} starts\n{'climb alone':30s} {M.show(base)}")
    for m in names:
        Q=M.load(m)
        for cap in caps:
            t=M.per(D,lambda v,k,a:M.after_search(Q[v,k],.5,score,cap=cap)); d=t[:,0]-base[:,0]; e=t[:,1]-base[:,1]; q=np.percentile(d[rng.integers(len(d),size=(10000,len(d)))].mean(1),[2.5,97.5])
            print(f"{m+f' {cap} images, climb':30s} {M.show(t)} | vs climb {d.mean():+.1f} ({q[0]:+.1f} to {q[1]:+.1f}), images {e.mean():+.1f} | low "+" ".join(f"{v[4:]}:{a:.0f}" for v,a in zip(D,t[:,0]) if a<80),flush=True)
            if log:
                with Path("outputs/model_search/variants.csv").open("a",newline="",encoding="utf-8") as h: csv.writer(h).writerow([time.strftime("%H:%M"),f"{m} first {cap} then climb",split,n,.5,*np.round([t[:,0].mean(),t[:,0].std(ddof=1),t[:,1].mean(),t[:,1].std(ddof=1),d.mean(),*q],2),"gain is against the climb alone"])
if __name__=="__main__": main(sys.argv[1:])
