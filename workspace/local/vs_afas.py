"""Our search next to the collaborator's controllers (local/sem-afas-review), per sample and with both ways of averaging."""
import sys; sys.path[:0]=["."]
import pickle,numpy as np,re
from pathlib import Path
from baselines import guided_search as G
D=Path('outputs/baselines/landscape_bo'); A=Path('local/sem-afas-review/night/out/j22_final/R.npz')
R=np.load(A); VS=[f'vol_{i:02d}' for i in range(1,41)]
def ours(v,tau,cap):
    d=pickle.load(open(D/f'{v}.pkl','rb')); c=tuple(d['c']); out=[]
    for at,l,g in d['rows']:
        o,n,tr=l; s=next(((n2,q) for n2,q,im,p in tr if n2>=4 and im and p>=tau),None)
        if cap==25 and n>24 and (s is None or s[0]>24): s=(24,next(q for n2,q,im,p in tr if n2==24))
        if s is None: ok,m=(o=='success'),n
        else: ok,m=tuple(s[1])==c,s[0]
        out.append((ok and m<=cap,min(m,cap)))
    return np.array(out,float)
def theirs(v,k): r=R[f'{k}__{v}']; return np.stack([r[:,0]==0,r[:,1]],1).astype(float)
def rl(v,cap): return np.array([[np.mean([q[0] for q in x]),np.mean([q[1] for q in x])] for (u,_),x in G.rl_results(cap).items() if u==v])
M={'RL agent, 50':lambda v:rl(v,50),'RL agent, 25':lambda v:rl(v,25),'ours stop80, 50':lambda v:ours(v,.8,50),'ours stop80, 25':lambda v:ours(v,.8,25),'ours stop90, 50':lambda v:ours(v,.9,50),'ours stop90, 25':lambda v:ours(v,.9,25),
 'AFAS no stencil, 50':lambda v:theirs(v,'cross2|b|cv5|50'),'AFAS no stencil, 25':lambda v:theirs(v,'cross2|b|cv5|25'),'AFAS stencil, 50':lambda v:theirs(v,'cross2|d|cv5|50'),'AFAS stencil, 25':lambda v:theirs(v,'cross2|d|cv5|25'),'AFAS stencil days out, 50':lambda v:theirs(v,'cross2|d|lso|50')}
T={k:{v:f(v) for v in VS} for k,f in M.items()}; easy=[v for v in VS if v not in ('vol_14','vol_16','vol_17')]
print(f"{'':28s}{'per start':>14s}{'per sample':>14s}{'without 14,16,17':>18s}{'1-13':>8s}{'14-40':>8s}")
for k,t in T.items():
    a=np.concatenate([t[v] for v in VS]).mean(0); m=np.array([t[v].mean(0) for v in VS]); e=np.array([t[v].mean(0) for v in easy]).mean(0)
    print(f"{k:28s}{100*a[0]:7.1f} /{a[1]:5.1f}{100*m[:,0].mean():7.1f} /{m[:,1].mean():5.1f}{100*e[0]:11.1f} /{e[1]:5.1f}{100*m[:13,0].mean():8.1f}{100*m[13:,0].mean():8.1f}")
print('\nper sample %: RL50, ours90, AFAS no stencil, AFAS stencil')
for v in VS:
    x=[100*T[k][v][:,0].mean() for k in ('RL agent, 50','ours stop90, 50','AFAS no stencil, 50','AFAS stencil, 50')]
    if min(x[1:])<97: print(v,*['%5.0f'%i for i in x])
import json; json.dump({k:{v:t[v].mean(0).tolist() for v in VS} for k,t in T.items()},open('outputs/claude_agents/vs_afas.json','w'))
