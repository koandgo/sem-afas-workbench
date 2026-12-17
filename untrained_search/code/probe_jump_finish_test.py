"""Locked setting (30% sure or 12 images, chosen on the 10 design samples), scored on the other 30 and on all 40, against RL on the same starts."""
import sys; sys.path.insert(0,'local'); import json,numpy as np; from probe_jump_finish import *
OTH=[v for v in range(1,41) if v not in DEV]; ALL=list(range(1,41)); rng=np.random.default_rng(0); A=json.load(open('outputs/claude_agents/inner_starts.json'))['arms']
def arm(k): p=A[k]['inner']['per']; return np.array([[*p[f'vol_{v:02d}'][:2],0] for v in ALL])
rl=arm('rl refused'); R={'RL agent, recorded images only':rl}; best={}; n=0
for s,nm in (('corrected','divided out'),('raw','left in')):
    S=sharp(s)
    for rep in 'ab':
        Q=[json.loads(x) for x in open(f'{D}/{s}_{rep}.jsonl')]; assert len(Q)==1794==len({(q['vol'],*q['start']) for q in Q}); t='' if rep=='a' else ' (repeat)'
        R[f'{nm}, no finish{t}']=per([(q['vol'],*replay(q,S,finish=False)) for q in Q],ALL); z=[(q['vol'],*replay(q,S,.3,12)) for q in Q]; assert max(r[2] for r in z)<=25; R[f'{nm}, with finish{t}']=per(z,ALL)
        if rep=='a': R[f'{nm}, climb only (control)']=per([(q['vol'],*replay(q,S,.3,3)) for q in Q],ALL); best[nm]=R[f'{nm}, with finish']; print(nm,'within one step',round(100*np.mean([r[3]<=1 for r in z]),1),'%; hit the 25 limit',round(100*np.mean([r[2]>=25 for r in z]),1),'%')
f=lambda m:f"{m[:,0].mean():5.1f} ± {m[:,0].std(ddof=1):4.1f}% in {m[:,1].mean():4.1f} ± {m[:,1].std(ddof=1):3.1f}"
i=np.array(OTH)-1; d=np.array(DEV)-1
for k,m in R.items(): print(f"{k:36s} 30 test: {f(m[i])} | design: {f(m[d])} | all 40: {f(m)}")
def diff(a,b,ix,nm):
    x=(a-b)[ix][:,:2]; b=x[rng.integers(len(x),size=(20000,len(x)))].mean(1); lo,hi=np.percentile(b,[2.5,97.5],axis=0); print(f"{nm}: success {x[:,0].mean():+.1f} ({lo[0]:+.1f} to {hi[0]:+.1f}), images {x[:,1].mean():+.1f} ({lo[1]:+.1f} to {hi[1]:+.1f}); better on {(x[:,0]>0).sum()}, worse on {(x[:,0]<0).sum()}")
for nm in best:
    for lab,ix in (('30 test',i),('all 40',np.arange(40))): diff(best[nm],rl,ix,f'{nm} with finish minus RL, {lab}'); diff(best[nm],R[f'{nm}, climb only (control)'],ix,f'{nm} with finish minus climb only, {lab}'); diff(best[nm],R[f'{nm}, no finish'],ix,f'{nm} with minus without finish, {lab}')
for nm in best: print(nm,'samples under 60%:',{v:round(float(best[nm][v-1,0])) for v in ALL if best[nm][v-1,0]<60},'| RL there:',{v:round(float(rl[v-1,0])) for v in ALL if best[nm][v-1,0]<60})
json.dump({k:m.tolist() for k,m in R.items()},open('outputs/probe_jump/finish_scores.json','w'))
