import sys,time; sys.path[:0]=[".","scripts","local"]
from tunelib import *
print(f'RL agent {100*RLS.mean():.1f}% in {RLN.mean():.1f}',flush=True); T={}
for name,q in (('mix (current)',{}),('map',{'pick':'map'}),('spread',{'pick':'spread'}),('info',{'pick':'info'}),('ei',{'pick':'ei'}),('ucb 1',{'pick':'ucb','beta':1.}),('ucb 2',{'pick':'ucb','beta':2.}),('thompson',{'pick':'thompson'}),('toptwo',{'pick':'toptwo'})):
    t=time.time(); R=[run({**q,'stop':2},r) for r in ('A','B')]
    for tau in (.8,.9): T[name,tau]=table([early(r,tau) for r in R]); print(line(f'{name} stop {tau}',T[name,tau],T.get(('mix (current)',tau))),flush=True)
    print(f'   all 24 images: {100*table(R)[:,0].mean():.1f}%  ({time.time()-t:.0f}s)',flush=True)
