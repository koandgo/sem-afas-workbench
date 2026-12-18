"""Where do the first stops (answer unchanged k times) go wrong? Tuning half."""
import sys; sys.path[:0]=[".","scripts","local"]
import pickle,numpy as np,collections
from baselines import guided_search as G
out=pickle.load(open('outputs/claude_agents/states_tune.pkl','rb'))
for cfg in ('plain','advisor'):
    for k in (4,5):
        w=collections.Counter(); n=0; tot=0; gap=collections.defaultdict(list)
        for o in out:
            if o['cfg']!=cfg: continue
            tot+=1
            h=next((r for r in o['rows'] if r[2] and r[3]>=k),None)
            if h is None: w['never',o['v'][4:]]+=1; continue
            n+=1; d=tuple(int(a-b) for a,b in zip(h[1],o['c']))
            if any(d):
                seen=o['c'] in set(h[5]); w[o['v'][4:],d,'best already imaged' if seen else 'not imaged']+=1
        print(cfg,k,'stops',n,'/',tot); [print('   ',a,b) for a,b in w.most_common(14)]
