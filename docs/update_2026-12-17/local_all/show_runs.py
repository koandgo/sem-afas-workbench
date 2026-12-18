import sys,glob,json; sys.path[:0]=[".","scripts","local"]
import numpy as np
from baselines import guided_search as G
for p in sorted(glob.glob(f'outputs/claude_agents/run_{sys.argv[1] if len(sys.argv)>1 else ""}*.json')):
    d=json.load(open(p)); R=d['runs']; x=d['summary']
    if ':drive' in d['spec']:
        for r in R: r['steps']=r['trace'][-1][0]+(r['outcome']=='left_area')
        x['images']=np.mean([r['steps'] for r in R])
    R25=G.rl_results(25); b=np.mean([[np.mean([q[0] for q in R25[r['v'],tuple(r['at'])]]),np.mean([q[1] for q in R25[r['v'],tuple(r['at'])]])] for r in R],0)
    print(f"{d['half']} {d['spec']:34s} n={x['n']} {100*x['success']:.1f}% in {x['images']:.1f} images, left {100*x['left']:.0f}% | RL {100*b[0]:.1f}% in {b[1]:.1f}")
    if ':drive' in d['spec']:
        for t in (.5,.6,.7,.8,.9,.95): 
            y=[next(((q==r['c'],n) for n,q,im,pp in r['trace'] if im and pp>=t),(r['outcome']=='success',r['steps'])) for r in R]; print(f"     sure {t}: {100*np.mean([a for a,_ in y]):.0f}% in {np.mean([n for _,n in y]):.1f}",end=';')
        print('\n     right answer by image:',{n:f"{100*np.mean([any(q[0]<=n and q[1]==r['c'] for q in r['trace'][-1:]) or any(q[0]==n and q[1]==r['c'] for q in r['trace']) for r in R]):.0f}%" for n in (8,12,16,20,24)})
