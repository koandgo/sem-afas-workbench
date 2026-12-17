"""Rebuild interrupted Claude-driven searches from the saved answers only (asks nothing new). replay.py HALF EVERY SPEC"""
import sys; sys.path[:0]=[".","scripts","local"]
import json,numpy as np
from baselines import guided_search as G, claude_search as CS
from baselines.claude_batch import Batch, SHORT
half,every,spec=sys.argv[1],int(sys.argv[2]),sys.argv[3]; m,e,role,o=spec.split(':'); o=dict(x.split('=') for x in o.split(',')); sure=float(o['sure'])
S=json.load(open('outputs/claude_agents/sets.json'))[half]; S=[s for i,s in enumerate(S) if (i%12)%every==(i//12)%every]; B=Batch(0.0)
runs=[CS.Driver(v,tuple(at),25,np.random.default_rng(1),images=24,sure=sure) for v,at in S]; cut=0
for r in runs:
    while r.question is not None:
        q=(SHORT[m],e,*CS.drive_question(r.v,r.question[1],0)); p=B._path(q)
        if not p.is_file(): r.question=None; r.outcome='interrupted'; r.final=r.trace[-1][1]; cut+=1; break
        r.send(json.loads(p.read_text(encoding='utf-8'))['answer'])
x=CS.summary(runs); json.dump(dict(spec=spec,half=half,every=every,interrupted=cut,summary=x,runs=CS.dump(runs)),open(f"outputs/claude_agents/run_{half}{every}_{spec.replace(':','_').replace('=','')}.json",'w')); print(spec,x,'interrupted',cut,'of',len(runs))
