"""Small test of the stopping cutoff on starts never used before: 5 new non-edge starts per sample, every version, all searches run to the end."""
import csv,sys; sys.path[:0]=[".","scripts","local"]
from pathlib import Path
import numpy as np, two_settings as TS
F=Path("outputs/fresh_starts_5.csv"); used={}; dac={}
for r in csv.DictReader(open("outputs/fixed_starts_100.csv",encoding="utf-8")):
    v,a=r["volume_id"],tuple(int(r[k]) for k in ("iz","ix","iy")); used.setdefault(v,set()).add(a)
    for j,(i,k) in enumerate(zip(a,("focus_dac","stig_x_dac","stig_y_dac"))): dac[v,j,i]=int(r[k])
if not F.is_file():
    rng=np.random.default_rng(20261216); rows=[]
    for v in TS.VS:
        sh=TS.score(v,"raw").shape; free=[a for a in np.ndindex(*sh) if all(0<b<h-1 for b,h in zip(a,sh)) and a not in used[v] and a!=tuple(int(b) for b in TS.best(v))]
        for o,i in enumerate(rng.choice(len(free),5,replace=False),1): a=free[i]; rows.append([v,o,*a,*(dac[v,j,b] for j,b in enumerate(a))])
    with F.open("w",newline="",encoding="utf-8") as f: w=csv.writer(f); w.writerow("volume_id order iz ix iy focus_dac stig_x_dac stig_y_dac".split()); w.writerows(rows)
S={v:[] for v in TS.VS}
for r in csv.DictReader(F.open(encoding="utf-8")): S[r["volume_id"]].append((int(r["order"]),tuple(int(r[k]) for k in ("iz","ix","iy"))))
TS.fixed=lambda first,last:{v:[x for x in q if first<=x[0]<=last] for v,q in S.items()}; TS.OUT=Path("outputs/fresh_stop_test"); TS.OUT.mkdir(exist_ok=True)
TS.run("known",sys.argv[1],1,int(sys.argv[2]))  # raw or corrected, starts per sample
