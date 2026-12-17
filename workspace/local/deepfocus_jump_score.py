"""Score outputs/deepfocus_jump/jump_<framing>.npz: how far the triangulated best setting is from the expert's, against staying put and against the sharpest image so far."""
import sys,numpy as np
fr=(sys.argv[1:] or ["scaled"])[0]; z=np.load(f"outputs/deepfocus_jump/jump_{fr}.npz"); S,B=z["series"],z["best"]; T=sorted(set(S)); G=lambda s:s.split("/")[0]
def ms(v,ix=None): m=np.array([np.mean(v[S==t]) for t in T if ix is None or G(t)==ix]); return f"{m.mean():.1f} ± {m.std(ddof=1):.1f}"
print(len(S),"starts,",len(T),"series; distance in steps (1 step = 2.5 um or 0.625 stigmator units)"); print("at the start: focus off by",ms(abs(B[:,0])),"steps; each stigmator off by",ms(abs(B[:,1:]).mean(1)))
for sig,nm in (("raw","left in"),("corrected","divided out")):
    for g in range(z[sig].shape[1]):
        q=z[sig][:,g]; e=abs(q[:,2]-B); in90=(q[:,0]<=B)&(B<=q[:,4]); w=q[:,4]-q[:,0]
        print(f"{nm:11s} {3*(g+1):2d} images: focus off by {ms(e[:,0])} (median {np.median(e[:,0]):.2f}), within 1 step {ms(100*(e[:,0]<=1))}%, closer than start {ms(100*(e[:,0]<abs(B[:,0])))}%, true focus inside its 90% range {ms(100*in90[:,0])}% (range {np.median(w[:,0]):.1f} wide) | stigmators off by {ms(e[:,1:].mean(1))} (median {np.median(e[:,1:]):.2f}), both within 1 {ms(100*(e[:,1:]<=1).all(1))}%, inside 90% range {ms(100*in90[:,1:].mean(1))}% | all three within 1 step {ms(100*(e<=1).all(1))}%")
    for ix in ("defocus_series","defocus_series_v2","neural_tissue","tin_on_carbon"):
        e1,e5=abs(z[sig][:,0,2]-B),abs(z[sig][:,-1,2]-B); print(f"    {ix:18s} focus after 3 images: off by {ms(e1[:,0],ix)}, within 1 step {ms(100*(e1[:,0]<=1),ix)}% | after 15: {ms(e5[:,0],ix)}, within 1 {ms(100*(e5[:,0]<=1),ix)}%, stigmators off {ms(e5[:,1:].mean(1),ix)}, all within 1 {ms(100*(e5<=1).all(1),ix)}%")
