"""Exports tables and per-start results into the AFAS package. Run from the SEM-FASTGym root."""
import sys; sys.path[:0]=["."]
import csv,json,pickle,shutil,numpy as np
from pathlib import Path
from baselines import guided_search as G
P=Path('local/afas-package/bayes_search'); VS=[f'vol_{i:02d}' for i in range(1,41)]; T=P/'tables'; R=P/'results'
lm={v:np.asarray(G.table(v)['measure__lmin'],np.float32) for v in VS}; np.savez_compressed(T/'lmin.npz',**lm)
bank={v:np.load(f'outputs/baselines/bank/{v}.npz') for v in VS}
for k,name in (('lmin2_mean','lmin_over_mean2'),('lmin2_var','lmin_over_variance')): np.savez_compressed(T/f'{name}.npz',**{v:np.asarray(bank[v][k],np.float32) for v in VS})
print('shapes',{lm[v].shape for v in VS},{bank[v]['lmin2_mean'].shape for v in VS},'margin frames in bank:',bank['vol_01']['lmin2_mean'].shape[0]-7)
shutil.copy('configs/folds_cv5.json',T/'folds_cv5.json'); shutil.copy('data/sem_fastgym_v1/volumes.csv',T/'volumes.csv')
for v in VS: assert lm[v].shape[0]-4==2*G.center(v)[0]+1 and len(set(lm[v].shape))==1
D={v:pickle.load(open(f'outputs/baselines/landscape_bo/{v}.pkl','rb')) for v in VS}; rl={c:G.rl_results(c) for c in (25,50)}
def stop(l,tau,cap,c):
    """The run was made with a 48-image limit and an almost-never stop; replay it as if it had stopped at certainty tau."""
    o,n,tr=l; s=next(((m,q) for m,q,im,p in tr if im and p>=tau),None)
    if cap==25 and n>24 and (s is None or s[0]>24): s=(24,next(q for m,q,im,p in tr if m==24))
    return (int(o=='success'),n) if s is None else (int(tuple(s[1])==c),s[0])
cols=['volume_id','start_z','start_x','start_y']+[f'{m}_{k}' for m in ('search80_cap25','search90_cap25','search80_cap50','search90_cap50','gp_cap25') for k in ('ok','images')]+[f'rl_cap{c}_seed{s}_{k}' for c in (25,50) for s in range(3) for k in ('ok','images')]
tr=[]; n=0
with (R/'per_start.csv').open('w',newline='') as fh:
    w=csv.writer(fh); w.writerow(cols)
    for v in VS:
        c=tuple(D[v]['c'])
        for at,l,g in D[v]['rows']:
            row=[v,*map(int,at)]
            for tau,cap in ((.8,25),(.9,25),(.8,50),(.9,50)): row+=stop(l,tau,cap,c)
            row+=[int(g[0]=='success'),g[1]]
            for cap in (25,50):
                for ok,k in rl[cap][v,tuple(int(i) for i in at)]: row+=[int(ok),k]
            w.writerow(row); n+=1
            tr.append((v,at,l))
print(n,'starts')
# every step of every run: lets anyone test other stopping rules without running a search
ln=np.array([len(l[2]) for _,_,l in tr],np.uint8); a=np.concatenate([np.array([q for _,q,_,_ in l[2]],np.int8) for *_,l in tr]); im=np.concatenate([np.array([i for *_,i,_ in l[2]],bool) for *_,l in tr]); p=np.concatenate([np.array([p for *_,p in l[2]],np.float16) for *_,l in tr])
np.savez_compressed(R/'traces.npz',volume=np.array([int(v[4:]) for v,*_ in tr],np.uint8),start=np.array([s for _,s,_ in tr],np.int8),length=ln,answer=a,imaged=np.packbits(im),sure=p,outcome=np.array([l[0] for *_,l in tr]))
print('trace numbers 1..n in order:',all([m for m,*_ in l[2]]==list(range(1,len(l[2])+1)) for *_,l in tr))
for f in sorted(P.rglob('*')):
    if f.is_file(): print(f'{f.stat().st_size/1e6:7.2f} MB',f.relative_to(P).as_posix())
