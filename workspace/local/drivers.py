"""Claude-driven searches, RL agent and the new search on exactly the same test starts and image limits."""
import sys,glob,json,pickle; sys.path[:0]=[".","scripts","local"]
import numpy as np
from baselines import guided_search as G
from test_half import play
free={(o['v'],tuple(o['at'])):o for o in pickle.load(open('outputs/claude_agents/test_runs.pkl','rb')) if o['kind']=='landscape'}; R25=G.rl_results(25)
def stop(r,t,n):
    """Answer when sure enough, or the current best guess after n images."""
    for k,q,im,p in r['trace']:
        if im and p>=t or k>=n: return q==r['c'],k
    k,q,_,_=r['trace'][-1]; return (q==r['c'] and r['outcome']!='left_area'),k+(r['outcome']=='left_area')
D={json.load(open(p))['spec'].split(':')[0]:json.load(open(p)) for p in glob.glob('outputs/claude_agents/run_test*drive*.json')}
common=None
for m,d in D.items(): k={(r['v'],tuple(r['at'])) for r in d['runs']}; common=k if common is None else common&k
print(len(common),'starts shared by all'); 
for n in (12,16,19,24):
    print(f'limit {n} images:',' | '.join(f"{m} {100*np.mean([stop(r,.8,n)[0] for r in d['runs'] if (r['v'],tuple(r['at'])) in common]):.0f}%@{np.mean([stop(r,.8,n)[1] for r in d['runs'] if (r['v'],tuple(r['at'])) in common]):.1f}"+('*' if n>19 and d.get('interrupted') else '') for m,d in D.items()),f"| new search {100*np.mean([play(free[k],.8,n+1)[0] for k in common]):.0f}%@{np.mean([play(free[k],.8,n+1)[1] for k in common]):.1f}")
print(f"RL agent (limit 25) {100*np.mean([np.mean([q[0] for q in R25[k]]) for k in common]):.0f}%@{np.mean([np.mean([q[1] for q in R25[k]]) for k in common]):.1f}; RL solved within 19 images {100*np.mean([np.mean([q[0] and q[1]<=19 for q in R25[k]]) for k in common]):.0f}%, within 16 {100*np.mean([np.mean([q[0] and q[1]<=16 for q in R25[k]]) for k in common]):.0f}%, within 12 {100*np.mean([np.mean([q[0] and q[1]<=12 for q in R25[k]]) for k in common]):.0f}%")
for m,d in D.items(): print(m,len(d['runs']),'starts, as run:',' '.join(f"sure {t}: {100*np.mean([stop(r,t,24)[0] for r in d['runs']]):.1f}%@{np.mean([stop(r,t,24)[1] for r in d['runs']]):.1f}" for t in (.6,.7,.8)),'left',round(100*np.mean([r['outcome']=='left_area' for r in d['runs']]),1),'interrupted',d.get('interrupted',0))
