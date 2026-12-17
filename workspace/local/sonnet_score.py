"""Search alone against search + Sonnet on the same starts, counted from the saved files and the recorded tables only.

  sonnet_score.py [file]      default outputs/sonnet_fair/known.json; writes outputs/claude_agents/sonnet_fair.json when every search has ended
"""
import csv,json,sys; sys.path[:0]=[".","scripts","local"]
from collections import defaultdict
from pathlib import Path
import numpy as np
import two_settings as TS  # only for the recorded scores
f=Path(sys.argv[1] if len(sys.argv)>1 and sys.argv[1]!="--all" else "outputs/sonnet_fair/known.json"); Q=json.loads(f.read_text()); t=lambda a:tuple(int(b) for b in a)
IN={(r["volume_id"],int(r["order"])) for r in csv.DictReader(open("outputs/fixed_starts_inner.csv",encoding="utf-8"))} if "--all" not in sys.argv else None  # no edge starts
T={(r["volume_id"],int(r["order"])):t(r[k] for k in ("iz","ix","iy")) for r in csv.DictReader(open("outputs/fixed_starts_100.csv",encoding="utf-8"))}
spent=[json.loads(l) for l in open("outputs/claude_agents/batch/spend.jsonl")]; usd=sum(r["usd"] for r in spent if r["tag"].startswith("fair")); rng=np.random.default_rng(0); out=[]
for signal in ("raw","corrected"):
    q=[x for x in Q if x["signal"]==signal and (IN is None or (x["sample"],x["order"]) in IN)]; done=[x for x in q if x["end"]]
    if not done: continue
    old={(r["sample"],r["order"]):r for r in map(json.loads,open(f"outputs/two_settings/{done[0]['setting']}_{signal}.jsonl"))}; arms=defaultdict(lambda:defaultdict(list)); bad=defaultdict(int); asked=sure=0
    for x in done:
        v,o=x["sample"],x["order"]; F=TS.score(v,signal); a=[t(i) for i in x["asked"]]; best=t(x["best"]); ans=t(x["favourite"])
        bad["start"]+=a[0]!=T[v,o]; bad["best"]+=best!=t(TS.best(v)); bad["repeat"]+=len(set(a))!=len(a); bad["too many"]+=len(a)>24; bad["answer never imaged, yet stopped"]+=x["end"]=="checked and sure" and ans not in a
        for i,g in zip(a,x["got"]):
            z=float(F[i]) if all(0<=b<h for b,h in zip(i,F.shape)) else None; z=None if z is None or not np.isfinite(z) else z; bad["score"]+=(z is None)!=(g is None) or (z is not None and abs(z-g)>1e-6)
        arms["sonnet"][v].append((ans==best,len(a)+(a[-1]!=ans))); asked+=len(x["reviews"]); sure+=x["end"]=="checked and sure"; r=old[v,o]
        for s in (.5,.75,.8,.9):
            n=next((i for i,(c,im) in enumerate(zip(r["certainty"],r["imaged"]),1) if im and c>=s),len(r["asked"])); y=t(r["favourite"][n-1]); arms[f"alone {s}"][v].append((y==best,n+(t(r["asked"][n-1])!=y)))
    vs=sorted(arms["sonnet"]); per={k:np.array([np.mean(g[v],0) for v in vs])*(100,1) for k,g in arms.items()}; row=dict(signal=signal,searches=len(done),of=len(q),questions=asked/len(done),sure=100*sure/len(done),problems={k:n for k,n in bad.items() if n},arms={})
    for k,p in per.items():
        d=per["sonnet"]-p; b=d[rng.integers(len(vs),size=(10000,len(vs)))].mean(1); row["arms"][k]=dict(s=[*p.mean(0).tolist(),*p.std(0,ddof=1).tolist()],low=p[:13].mean(0).tolist()+p[:13].std(0,ddof=1).tolist() if len(vs)==40 else None,high=p[13:].mean(0).tolist()+p[13:].std(0,ddof=1).tolist() if len(vs)==40 else None,
            gain=d.mean(0).tolist(),gain_sd=d.std(0,ddof=1).tolist(),range=np.percentile(b,[2.5,97.5],axis=0).T.tolist(),better=int((d[:,0]>0).sum()),worse=int((d[:,0]<0).sum()))
    out.append(row); print(f"\n{signal}: {len(done)} of {len(q)} searches, {row['questions']:.2f} questions each, Sonnet stopped {row['sure']:.0f}%, problems {row['problems']}")
    for k,a in row["arms"].items(): print(f"  {k:10s} {a['s'][0]:.1f} ± {a['s'][2]:.1f}% in {a['s'][1]:.1f} ± {a['s'][3]:.1f} images"+("" if k=="sonnet" else f" | Sonnet gains {a['gain'][0]:+.1f} ± {a['gain_sd'][0]:.1f} (95% {a['range'][0][0]:+.1f} to {a['range'][0][1]:+.1f}), images {a['gain'][1]:+.2f} ({a['range'][1][0]:+.2f} to {a['range'][1][1]:+.2f}), better on {a['better']}, worse on {a['worse']}"))
print(f"\nspent ${usd:.2f}")
if IN and f.name=="known.json" and out and all(r["searches"]==r["of"] for r in out): Path("outputs/claude_agents/sonnet_fair.json").write_text(json.dumps(dict(usd=usd,rows=out),indent=1)); print("saved")
