"""Does our sharpness score lean on brightness drift? Compares raw lmin with brightness- and contrast-corrected versions, recorded images only."""
import sys; sys.path[:0]=["."]
import numpy as np
from scipy.stats import spearmanr
from baselines import guided_search as G
rows=[]; I=(slice(2,-2),)*3
for i in range(1,41):
    v=f'vol_{i:02d}'; z=np.load(f'outputs/baselines/bank/{v}.npz'); c=tuple(G.center(v)); f={k:z[k][I] for k in z.files if k!='tiles'}
    M=np.sqrt(f['lmin2']/f['lmin2_mean']) if 'lmin2' in f else np.sqrt(np.asarray(G.table(v)['measure__lmin'])[I]/f['lmin2_mean']); raw=f['lmin2'] if 'lmin2' in f else np.asarray(G.table(v)['measure__lmin'])[I]
    d=np.abs(np.stack(np.indices(M.shape),-1)-np.array(c)).max(-1)
    nb=[tuple(np.add(c,e)) for e in np.vstack([np.eye(3,dtype=int),-np.eye(3,dtype=int)])]
    r=dict(v=v)
    for k,a in (('bright',M),('raw',raw),('mean',f['lmin2_mean']),('var',f['lmin2_var'])):
        r[k]=(int((a>a[c]).sum())+1, sum(a[c]>a[n] for n in nb)); r['rho_'+k]=spearmanr(d.ravel(),a.ravel())[0]
    r['range']=100*(M.max()/M.min()-1); r['edge']=100*(M[c]/np.median(M[d==d.max()])-1); rows.append(r)
print('sample  brightness: rank of best, neighbours beaten, corr with distance, best vs far edge | rank of best (neighbours beaten of 6): raw lmin | / mean^2 | / variance')
for r in rows: print(r['v'],'%4d %d %+.2f %+5.1f%% (range %4.1f%%) | %4d (%d) | %4d (%d) | %4d (%d)'%(*r['bright'],r['rho_bright'],r['edge'],r['range'],*r['raw'],*r['mean'],*r['var']))
for k in ('bright','raw','mean','var'):
    q=lambda s:'%d of %d'%(sum(r[k][1]==6 for r in s),len(s)); p=lambda s:'%d of %d'%(sum(r[k][0]==1 for r in s),len(s))
    print(f'{k:7s} best setting beats all 6 neighbours: 1-13 {q(rows[:13])}, 14-40 {q(rows[13:])} | is the overall top: 1-13 {p(rows[:13])}, 14-40 {p(rows[13:])}')
