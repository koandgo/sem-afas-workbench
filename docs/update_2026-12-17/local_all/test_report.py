import sys; sys.path[:0]=[".","scripts","local"]
import pickle,numpy as np,json
from baselines import guided_search as G
from test_half import play
half=sys.argv[1]; out=pickle.load(open(f'outputs/claude_agents/{half}_runs.pkl','rb')); d=G.difficulty(); rng=np.random.default_rng(0)
key=lambda o:(o['v'],tuple(o['at'])); vs=sorted({o['v'] for o in out},key=d.get)
def boot(a,v):
    """95% interval, resampling whole samples because starts on one sample are alike."""
    g=np.array([a[v==x].mean() for x in vs]); b=g[rng.integers(len(g),size=(5000,len(g)))].mean(1); return np.percentile(b,[2.5,97.5])
print(f'{half} half: {len(vs)} samples, {sum(o["kind"]=="landscape" for o in out)} starts')
for cap in (25,50):
    R=G.rl_results(cap); base={k:(np.mean([r[0] for r in x]),np.mean([r[1] for r in x])) for k,x in R.items()}
    ks=[key(o) for o in out if o['kind']=='landscape']; print(f'cap {cap}:  RL agent {100*np.mean([base[k][0] for k in ks]):.1f}% in {np.mean([base[k][1] for k in ks]):.1f} images')
    for kind,taus in (('landscape',(.5,.8,.98,2)),('gp',(5,8,99)),('gp-teng',(8,99))):
        rs=[o for o in out if o['kind']==kind]; v=np.array([o['v'] for o in rs]); b=np.array([base[key(o)] for o in rs])
        for tau in taus:
            x=np.array([play(o,tau,cap) for o in rs],float); df=x[:,0]-b[:,0]; lo,hi=boot(df,v)
            print(f'   {kind:10s} stop {tau:<4} {100*x[:,0].mean():5.1f}% in {x[:,1].mean():4.1f} images | minus RL {100*df.mean():+5.1f} points (95% {100*lo:+.0f} to {100*hi:+.0f}), images {x[:,1].mean()-b[:,1].mean():+.1f}')
R=G.rl_results(25); rs=[o for o in out if o['kind']=='landscape']
print('by how many of the 3 RL seeds solved the start at 25 images:')
for k in range(4):
    g=[o for o in rs if sum(r[0] for r in R[key(o)])==k]
    if g: x=np.array([play(o,.8,25) for o in g],float); print(f'   {k}/3: {len(g)} starts, landscape {100*x[:,0].mean():.0f}% in {x[:,1].mean():.1f} images, RL {100*k/3:.0f}%')
print('by sample (hardest for RL first): sample RL25 -> landscape stop .8')
print('  ',' '.join(f"{v[4:]}:{100*np.mean([np.mean([r[0] for r in R[key(o)]]) for o in rs if o['v']==v]):.0f}>{100*np.mean([play(o,.8,25)[0] for o in rs if o['v']==v]):.0f}" for v in vs))
