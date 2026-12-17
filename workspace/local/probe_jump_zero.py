"""The samples the untrained search always misses: where does it stop, and where does the blur formula put the best setting given all 27 images around the expert's choice?"""
import sys; sys.path.insert(0,'local'); import json,itertools,collections,numpy as np,torch,probe_jump as p
Z=[12,13,14,16,17,21,24,25,27,37]; data=p.load('outputs/probe_jump/spectra.npz'); by=collections.defaultdict(list)
for q in map(json.loads,open('outputs/probe_jump/held_corrected.jsonl')): by[q['vol']].append((tuple(int(a+b) for a,b in zip(q['start'],q['answer'])),q['images'],q['p']))
c=dict(p.CFG,limit=40); s=p.Search(data,[(v,(0,0,0)) for v in Z],'corrected',c,'cuda'); s.R=None; pts=[(0,0,0)]+[q for q in itertools.product((-1,0,1),repeat=3) if any(q)]
for b in range(len(Z)):
    for q in pts: s.look(b,q)
s.n=27; s.th=s.draw(c['first']); s.update(None,s.evidence()); m=s.th.mean(1).cpu().numpy(); sd=s.th.std(1).cpu().numpy()
for b,v in enumerate(Z): print(v,'formula puts best at',np.round(m[b,:3],2),'±',np.round(sd[b,:3],2),'| search stopped at',' '.join(f'{a}/{n}im' for a,n,_ in by[v]))
