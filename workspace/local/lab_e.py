import sys; sys.path[:0]=[".","scripts"]
import json, numpy as np, collections
from baselines import guided_search as G
out=json.load(open('outputs/claude_agents/lab_d.json')); d=G.difficulty()
for m in ('lmin n0.02 u1.0','lmin n0.1 u2.0','lmin n0.1 u2.0 +advisor','lmin n0.1 u2.0 +both'):
    rs=[o for o in out if o[2]==m]; ok=lambda x:list(x[1:4])==[0,0,0]
    print(m); g=collections.defaultdict(list)
    for o in rs: g[o[0]].append(o)
    print('  misses at end:',{v[4:]:[sum(map(abs,o[5][-1][1:4])) if o[3]!='left_area' else 'L' for o in os if not ok(o[5][-1]) or o[3]=='left_area'] for v,os in sorted(g.items(),key=lambda q:d[q[0]]) if any(not ok(o[5][-1]) or o[3]=='left_area' for o in os)})
    first=[next((x[0] for x in o[5] if ok(x)),None) for o in rs]; seen=[next((x[0] for x in o[5] if ok(x) and x[4]),None) for o in rs]
    print('  ever answered right',round(np.mean([f is not None for f in first]),3),' first-right image: mean',round(np.mean([f for f in first if f]),1),' answered+imaged: mean',round(np.mean([f for f in seen if f]),1))
    for k in (2,3,4,5,6,8,10):
        x=[]
        for o in rs:
            h=next((q for q in o[5] if q[4] and q[5]>=k and q[0]>=6),o[5][-1] if o[5] else [40,9,9,9,0,0]); left=o[3]=='left_area' and h is o[5][-1]
            x.append((ok(h) and not left, o[4] if left else h[0]))
        x=np.array(x,float); print(f'   stop after {k} unchanged: exact {100*x[:,0].mean():.1f} images {x[:,1].mean():.1f}',end=';')
    print()
