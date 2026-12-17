"""Independent recount of the two-settings searches from the saved files (no import of the helper's scoring)."""
import json, csv, sys, numpy as np
from collections import defaultdict
R="outputs/two_settings/"; N=int(sys.argv[1]) if len(sys.argv)>1 else 10; TAU=float(sys.argv[2]) if len(sys.argv)>2 else .5
T={(r["volume_id"],int(r["order"])):tuple(int(r[k]) for k in("iz","ix","iy")) for r in csv.DictReader(open("outputs/fixed_starts_100.csv"))}
import glob
for k in ("known_raw","known_corrected","new_raw","new_corrected"):
    g=defaultdict(list); bad=0; best=defaultdict(set)
    for l in open(R+k+".jsonl"):
        d=json.loads(l); v=d["sample"]; v=v if isinstance(v,str) else f"vol_{v:02d}"
        if d["order"]>N: continue
        bad+=tuple(d["start"])!=T[v,d["order"]]; best[v].add(tuple(d["best"]))
        a=[tuple(x) for x in d["asked"]]; n=len(a); end=n
        for i,(c,im) in enumerate(zip(d["certainty"],d["imaged"])):
            if im and c>=TAU: end=i+1; break
        ans=tuple(d["favourite"][end-1]); back=a[end-1]!=ans
        ref=sum(x is None for x in d["got"][:end])
        g[v].append((ans==tuple(d["best"]),end+back,ref/end,end<n))
    m=np.array([np.mean(g[v],0) for v in sorted(g)]); lo=np.arange(1,41)<=13
    print(k,"searches",sum(map(len,g.values())),"wrong starts",bad,"| %.1f in %.1f"%(100*m[:,0].mean(),m[:,1].mean()),"| 1-13 %.1f | 14-40 %.1f | refused %.0f%% | stopped sure %.0f%%"%(100*m[lo,0].mean(),100*m[~lo,0].mean(),100*m[:,2].mean(),100*m[:,3].mean()))
