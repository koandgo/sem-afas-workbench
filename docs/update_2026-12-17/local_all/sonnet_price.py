"""How many questions Sonnet would get under the new rules, from saved searches (no path changes), and what that costs."""
import sys,json; sys.path[:0]=[".","scripts","local"]
import numpy as np
from collections import defaultdict
old=[q for k in ("run_test2_sonnet_medium_review_pics1_sure.75","run_tune2_sonnet_medium_review_pics1") for q in [json.load(open(f"outputs/claude_agents/{k}.json"))]]
rev=[r for q in old for x in (q["runs"] if isinstance(q,dict) else q) for r in x["reviews"]]
p=np.array([r[2] for r in rev]); b=np.array([r[4] for r in rev]); edges=[.4,.5,.6,.7,.8,.9,1.01]
stop=[float((b[(p>=a)&(p<c)]>=.75).mean()) for a,c in zip(edges,edges[1:])]; print("earlier reviews",len(p),"share that stopped, by program certainty",dict(zip(edges,np.round(stop,2))))
rng=np.random.default_rng(0)
for k in ("known_raw","known_corrected","new_raw","new_corrected"):
    Q=[json.loads(l) for l in open(f"outputs/two_settings/{k}.jsonl")]; Q=[q for q in Q if q["order"]<=30]; worst,like,never,rows=[],[],0,[]
    for q in Q:
        last=None;n0=0;w=l=0;done=False
        for n,(f,c,z) in enumerate(zip(q["favourite"],q["certainty"],q["imaged"]),1):
            if n>=24: break
            if z and c>=.4 and n>=5 and (f!=last or n>=n0+2):
                last,n0=f,n; w+=1
                if not done: l+=1; rows.append(n); done=rng.random()<stop[min(int((c-.4)*10),5)]
        worst.append(w); like.append(l); never+=w==0
    print(k,len(Q),"searches | questions per search: likely %.2f, most (Sonnet never says stop) %.2f | never asked %.0f%% | images so far when asked %.1f"%(np.mean(like),np.mean(worst),100*never/len(Q),np.mean(rows)))
