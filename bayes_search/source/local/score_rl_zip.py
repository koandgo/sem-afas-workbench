"""Scores a retrained RL agent from its molab zip: 25 images, recorded images only, moves past the range refused.
python -I local/score_rl_zip.py ZIP "rl recorded raw"      reads the CSV files in memory, unpacks nothing"""
import sys,csv,io,json,re,zipfile
from pathlib import Path
import numpy as np
VS=[f"vol_{i:02d}" for i in range(1,41)]; NUM=np.arange(1,41); GROUPS={"all":NUM>0,"1-13":NUM<=13,"14-40":NUM>=14,"no 14,16,17":~np.isin(NUM,(14,16,17))}
def ci(d): b=d[np.random.default_rng(0).integers(40,size=(5000,40))].mean(1); return np.percentile(b,[2.5,97.5])
show=lambda t:" | ".join(f"{g} {100*t[m,0].mean():.1f} ± {100*t[m,0].std(ddof=1):.1f} % in {t[m,1].mean():.1f} ± {t[m,1].std(ddof=1):.1f}" for g,m in GROUPS.items())
path,name=Path(sys.argv[1]),sys.argv[2]; R={}; runs=set(); blocked=[]
with zipfile.ZipFile(path) as z:
    assert z.testzip() is None,"damaged zip"
    for n in z.namelist():
        m=re.search(r"rl_b25/rl_plain47_s(\d)/fold(\d)/eval_val_final\.csv$",n)
        if m:
            runs.add(m.groups())
            for r in csv.DictReader(io.TextIOWrapper(z.open(n),encoding="utf-8")): k=(r["grid_id"],*(int(float(r[c])) for c in ("start_z","start_x","start_y"))); R.setdefault(k,[]).append((r["outcome"]=="success",int(r["steps"])))
        if re.search(r"fold\d/config\.json$",n): c=json.loads(z.read(n)); blocked.append(c.get("out_of_bounds",c.get("config",{}).get("out_of_bounds")))
print(len(runs),"models |",len(R),"starts, seeds per start",sorted({len(v) for v in R.values()}),"| most steps",max(s for v in R.values() for _,s in v),"| out-of-range rule in the saved configs",sorted(set(map(str,blocked))))
old=json.load(open("outputs/claude_agents/real_use_rl.json")); P={m:{} for m in old}
for m in old:
    for s,v,a,o,n,k in old[m]: P[m].setdefault((v,*a),[]).append((o=="ok",n))
S=[(r["volume_id"],int(r["focus_dac"]),int(r["stig_x_dac"]),int(r["stig_y_dac"])) for r in csv.DictReader(open("outputs/fixed_starts_100.csv"))]
def table(D,keys):
    by={v:[] for v in VS}
    for k in keys: by[k[0]]+=D[k]
    return np.array([np.mean(np.array(by[v],float),0) for v in VS])
assert len(runs)==15 and all(len(R.get(k,[]))==3 for k in S),"some models or starts are missing"
for title,keys in (("4,000 fixed starts",S),(f"all {len(R):,} starts",list(R))):
    t,a,b=table(R,keys),table(P["open"],keys),table(P["block"],keys); print(title)
    for n,x in (("published",a),("published, with refusals",b),(name,t)): print(f"  {n:26s} {show(x)}")
    for n,x in (("published",a),("published, with refusals",b)): d=t[:,0]-x[:,0]; lo,hi=ci(d); print(f"  {name} minus {n}: {100*d.mean():+.1f} ({100*lo:+.0f} to {100*hi:+.0f})")
    if len(keys)==4000 and sys.argv[-1]!="dry":
        p=Path("outputs/claude_agents/two_settings.json"); J=json.loads(p.read_text()) if p.is_file() else {}; J[name]=dict(starts=4000,seeds=3,per={v:[float(t[i,0]),float(t[i,1])] for i,v in enumerate(VS)}); p.write_text(json.dumps(J,indent=1))
