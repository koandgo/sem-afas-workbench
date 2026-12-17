"""claude_run.py HALF EVERY MODEL:EFFORT:ROLE[:opt=val,...][!]  ('!' = live, not batch)"""
import sys; sys.path[:0]=[".","scripts","local"]
import json,numpy as np,time
from baselines import guided_search as G, landscape_bo as L, claude_search as CS
from baselines.claude_batch import Batch
P={k:tuple(v) if isinstance(v,list) else v for k,v in json.load(open('outputs/claude_agents/final.json')).items()}
half,every=sys.argv[1],int(sys.argv[2]); S=json.load(open('outputs/claude_agents/sets.json'))[half]
S=[s for i,s in enumerate(S) if (i%12)%every==(i//12)%every]   # spread over every sample and the easy-to-hard range
R25,R50=G.rl_results(25),G.rl_results(50); B=Batch(25.0)
base=[[np.mean([r[j] for r in R[v,tuple(at)]]) for R in (R25,R50) for j in (0,1)] for v,at in S]; b=np.mean(base,0)
print(f'{half}: {len(S)} starts. RL agent {100*b[0]:.1f}% in {b[1]:.1f} images (cap 25), {100*b[2]:.1f}% in {b[3]:.1f} (cap 50)',flush=True)
for spec in sys.argv[3:]:
    live=spec.endswith('!'); m,e,role,*o=spec.rstrip('!').split(':'); o=dict(x.split('=') for x in o[0].split(',')) if o else {}; t=time.time(); B0=B.spent
    pics,sure=int(o.get('pics',0)),float(o.get('sure',.9 if role=='drive' else .8)); cap=int(o.get('cap',25))
    if role=='drive': runs=[CS.Driver(v,tuple(at),cap,np.random.default_rng(1),images=cap-1,sure=sure) for v,at in S]
    else: runs=[L.Run(v,tuple(at),cap,{**P,'images':cap-1,'stop':1.1},review=CS.Asker(float(o.get('ask',.4)))) for v,at in S]
    CS.play(runs,m,e,B,live=live,tag=spec,pictures=pics,sure=sure,weight=float(o.get('w',.5)),use_check=o.get('check','1')=='1',hint=o.get('hint')=='1')
    x=CS.summary(runs); json.dump(dict(spec=spec,half=half,every=every,summary=x,runs=CS.dump(runs)),open(f"outputs/claude_agents/run_{half}{every}_{spec.rstrip('!').replace(':','_').replace('=','').replace(',','_')}.json",'w'))
    print(f"{spec:44s} {100*x['success']:5.1f}% in {x['images']:4.1f} images, left area {100*x['left']:.1f}%, ${B.spent-B0:.2f}, {(time.time()-t)/60:.0f} min",flush=True)
