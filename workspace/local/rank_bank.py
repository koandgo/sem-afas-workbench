"""Rank the single-image sharpness measures in the bank (incl. the SIFT-style keypoint ones) by how well they find the recorded best setting.
Best = grid centre (the dataset puts the answer there). Recorded grid only (2-step simulated margin removed).
Per measure: volumes where the centre is the argmax; mean fraction of recorded settings scoring above the centre; mean Spearman with minus distance.
Split by recording style: volumes 1-13 (row by row) and 14-40 (outward from best, where brightness drift leaks)."""
import csv, numpy as np
from scipy.stats import spearmanr
vols=list(csv.DictReader(open("local/afas-package/bayes_search/tables/volumes.csv")))
R={}
for r in vols:
    v=r["volume_id"]; g=int(r["grid_size"]); n=g//2; z=np.load(f"outputs/baselines/bank/{v}.npz"); m=(z["lmin2"].shape[0]-g)//2
    idx=np.arange(g)-n; D=np.sqrt(sum(a**2 for a in np.meshgrid(idx,idx,idx,indexing="ij")))
    for k in z.files:
        if k=="tiles": continue
        a=z[k][m:m+g,m:m+g,m:m+g]
        if not np.isfinite(a).all(): continue
        c=a[n,n,n]; R.setdefault(k,{})[int(v[4:])]=(int(c>=a.max()-1e-12),float((a>c).sum()/(a.size-1)),float(spearmanr(a.ravel(),-D.ravel()).statistic))
def agg(d):
    if not d: return (0,0,float('nan'),float('nan'),float('nan'))
    t=np.array(list(d.values())); return (int(t[:,0].sum()),len(t),t[:,1].mean(),t[:,2].mean(),t[:,2].std(ddof=1))
rows=[]
for k,d in R.items():
    a=agg(d); e=agg({i:x for i,x in d.items() if i<=13}); l=agg({i:x for i,x in d.items() if i>=14})
    rows.append((k,)+a+e+l)
rows.sort(key=lambda r:-r[4])
hdr="measure,best_n,of,frac_above,rho,rho_sd,best_n_1_13,of_1_13,frac_above_1_13,rho_1_13,rho_sd_1_13,best_n_14_40,of_14_40,frac_above_14_40,rho_14_40,rho_sd_14_40"
with open("outputs/sift_and_bank/bank_ranking.csv","w") as f:
    f.write(hdr+"\n")
    for r in rows: f.write(",".join(str(x) if isinstance(x,(str,int)) else f"{x:.4f}" for x in r)+"\n")
print(f"{'measure':12s} {'best/40':>8s} {'frac>':>6s} {'rho':>12s} | 1-13 best rho | 14-40 best rho")
for r in rows: print(f"{r[0]:12s} {r[1]:>3d}/{r[2]:<3d} {r[3]:6.3f} {r[4]:6.3f}±{r[5]:.2f} | {r[6]:>2d}/{r[7]} {r[9]:6.3f} | {r[11]:>2d}/{r[12]} {r[14]:6.3f}")
