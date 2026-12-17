"""Every contender against the RL agent on identical test starts, with intervals that resample whole samples."""
import sys,json,pickle,glob; sys.path[:0]=[".","scripts","local"]
import numpy as np
from baselines import guided_search as G
from test_half import play
from drivers import stop
R=G.rl_results(25); d=G.difficulty(); out=pickle.load(open('outputs/claude_agents/test_runs.pkl','rb')); rows=[]; rng=np.random.default_rng(0)
def add(name,per,cost=0.):
    ks=list(per); v=np.array([k[0] for k in ks]); x=np.array([per[k] for k in ks],float); b=np.array([[np.mean([q[j] for q in R[k]]) for j in (0,1)] for k in ks]); vs=sorted(set(v)); df=x[:,0]-b[:,0]
    g=np.array([df[v==q].mean() for q in vs]); bs=g[rng.integers(len(g),size=(10000,len(g)))].mean(1); strata={k:(int(m.sum()),float(x[m,0].mean()),float(x[m,1].mean())) for k in range(4) if (m:=np.array([sum(q[0] for q in R[z])==k for z in ks])).any()}
    sd=lambda a:float(np.std([a[v==q].mean() for q in vs],ddof=1))  # spread between samples
    rows.append(dict(sd=sd(x[:,0]),images_sd=sd(x[:,1]),rl_sd=sd(b[:,0]),rl_images_sd=sd(b[:,1]),name=name,n=len(ks),success=float(x[:,0].mean()),images=float(x[:,1].mean()),rl=float(b[:,0].mean()),rl_images=float(b[:,1].mean()),gain=float(df.mean()),lo=float(np.percentile(bs,2.5)),hi=float(np.percentile(bs,97.5)),cost=cost,strata=strata))
    r=rows[-1]; print(f"{name:34s} n={r['n']:3d} {100*r['success']:.1f}% in {r['images']:.1f} | RL {100*r['rl']:.1f}% in {r['rl_images']:.1f} | gain {100*r['gain']:+.0f} ({100*r['lo']:+.0f} to {100*r['hi']:+.0f}) | ${cost:.4f}/search | by RL seeds solved:",' '.join(f"{k}/3 {100*s[1]:.0f}%" for k,s in strata.items()))
F={(o['v'],tuple(o['at'])):o for o in out if o['kind']=='landscape'}
add('New search, stop at 80%',{k:play(o,.8,25) for k,o in F.items()}); add('New search, stop at 90%',{k:play(o,.9,25) for k,o in F.items()}); add('New search, no early stop',{k:play(o,2,25) for k,o in F.items()})
add('GP search + RL sharpness signal',{(o['v'],tuple(o['at'])):play(o,8,25) for o in out if o['kind']=='gp'}); add('GP search, old signal',{(o['v'],tuple(o['at'])):play(o,99,25) for o in out if o['kind']=='gp-teng'})
import re; cost={}
for l in open('outputs/claude_agents/batch/spend.jsonl'): r=json.loads(l); k=re.sub(r' round \d+','',r['tag']); cost[k]=cost.get(k,0)+r['usd']
for p in sorted(glob.glob('outputs/claude_agents/run_test*.json')):
    q=json.load(open(p)); n=len(q['runs']); c=cost[q['spec']]/n; m=q['spec'].split(':')[0].title()
    if 'review' in q['spec']: add(f'New search + {m} check',{(r['v'],tuple(r['at'])):(r['outcome']=='success',r['steps']) for r in q['runs']},c)
    else: add(f'{m} drives',{(r['v'],tuple(r['at'])):stop(r,.8,24) for r in q['runs']},c)
json.dump(rows,open('outputs/claude_agents/final_table.json','w'),indent=1)
