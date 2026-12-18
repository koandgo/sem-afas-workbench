"""Checks saved searches against the recorded tables without using the search code."""
import sys,json,csv; sys.path[:0]=["."]
import numpy as np
from pathlib import Path
from baselines import guided_search as G
starts={(r["volume_id"],int(r["order"])):(int(r["iz"]),int(r["ix"]),int(r["iy"])) for r in csv.DictReader(open("outputs/fixed_starts_100.csv"))}
DAYS=((1,7),(8,13),(14,15),(16,17),(18,24),(25,31),(32,40)); day=lambda v:next(k for k,(a,b) in enumerate(DAYS) if a<=int(v[4:])<=b)
for p in sorted(Path("outputs/two_settings").glob("*_*.jsonl")):
    Q=[json.loads(l) for l in p.open()]; key="lmin2" if "_raw" in p.name else "lmin2_mean"; T={}; bad=dict(start=0,score=0,refusal=0,repeat=0,best=0,flag=0,length=0,far=0)
    for q in Q:
        v=q["sample"]
        if v not in T:
            with np.load(f"outputs/baselines/bank/{v}.npz") as z: T[v]=np.log(z[key][2:-2,2:-2,2:-2].astype(float)); t=G.table(v); assert T[v].shape==(len(t["z_vals"]),len(t["x_vals"]),len(t["y_vals"])),v
        f=T[v]; A=[tuple(a) for a in q["asked"]]; bad["start"]+=A[0]!=starts[v,q["order"]]; bad["repeat"]+=len(set(A))!=len(A); bad["best"]+=tuple(q["best"])!=tuple(int(a) for a in G.center(v)); bad["length"]+=len(A)!=24
        bad["far"]+=max(abs(a-b) for x in A for a,b in zip(x,A[0]))>10
        for i,(a,g) in enumerate(zip(A,q["got"])):
            inside=all(0<=x<n for x,n in zip(a,f.shape)); bad["refusal"]+=inside!=(g is not None); bad["score"]+=inside and abs(g-f[a])>1e-3; bad["flag"]+=bool(q["imaged"][i])!=(tuple(q["favourite"][i]) in [x for x,h in zip(A[:i+1],q["got"]) if h is not None])
    print(p.name,len(Q),"searches",len({(q["sample"],q["order"]) for q in Q}),"distinct | problems:",bad)
M=[json.loads(l) for l in open("outputs/two_settings/models.jsonl")]
fold={v:f for f in json.load(open("configs/folds_cv5.json"))["folds"] for v in f["val"]}
print("known groups",sum(m["setting"]=="known" for m in M),"| groups that saw a same-day or same-fold sample:",sum(any(day(u)==day(v) or u in fold[v]["val"] for u in m["train"] for v in m["samples"]) for m in M if m["setting"]=="known"),"| new groups that list any sample to learn from:",sum("train" in m for m in M if m["setting"]=="new"))
