"""Does the untrained triangulation point to the right setting on DeepFocus images?  Frozen search settings, nothing tuned here.
Units fixed beforehand: one step = 2.5 um of focus and 0.625 stigmator units, so the +-5 um images are the search's own +-2-step probes (the only pair recorded in all 47 series) and the recorded range is about +-8 steps.
Each start: its image and its two focus probes -> cloud of possible best settings.  Then the same three images at other random recorded settings of that series are added, one setting at a time.  The focused images are never given to it.
    python local/deepfocus_jump.py [scaled|native]   -> outputs/deepfocus_jump/jump_<framing>.npz"""
import os,sys; os.environ["OMP_NUM_THREADS"]="1"; sys.path.insert(0,"local"); import numpy as np
from concurrent.futures import ProcessPoolExecutor
U=np.array([2500.,625.,625.]); FR={"scaled":0,"native":1}; GROUPS=5
def rows():
    z=np.load(os.environ.get("DF_SPECTRA","outputs/deepfocus_jump/spectra.npz")); s,a,k=z["series"],z["at"].astype(float),z["kind"]; out=[]; rng=np.random.default_rng(0)
    for t in sorted(set(s)):
        i=np.flatnonzero((s==t)&(k==0)); key=[tuple(q) for q in a[i,:3]]; sets=sorted(set(key)); tri=[[i[[j for j in range(len(i)) if key[j]==q and a[i[j],3]==p][0]] for p in (0,5000,-5000)] for q in sets]
        for n in range(len(sets)): o=[n]+[int(m) for m in rng.permutation(len(sets)) if m!=n][:GROUPS-1]; out.append((t,sets[n],[r for m in o for r in tri[m]]))
    return out
def job(a):
    part,fr,signal,seed=a; keep=f"outputs/deepfocus_jump/part_{fr}_{signal}_{seed}.npy"
    if os.path.exists(keep): return np.load(keep)
    import torch; torch.set_num_threads(1); from probe_jump import Search,CFG
    z=np.load("outputs/deepfocus_jump/spectra.npz"); x=z["x"][:,FR[fr]].astype(np.float64); at=z["at"].astype(float); c=dict(CFG,seed=seed,limit=3*GROUPS); fake={0:({},None,None,None)}; s=Search(fake,[(0,(0,0,0))]*len(part),signal,c,"cpu"); s.R=None; out=[]
    for b,(t,o,r) in enumerate(part):
        for j,i in enumerate(r):
            d=(at[i,:3]+[at[i,3],0,0]-np.array(o))/U; snr=np.exp(x[i,:96])-1; y=np.log(np.maximum(snr,.05))+x[i,96]-(2*x[i,97] if signal=="corrected" else 0); s.pos[b,j]=torch.tensor(d,dtype=torch.float32); s.Y[b,j]=torch.tensor(y,dtype=torch.float32); s.V[b,j]=torch.tensor(np.where(snr>c["snr"],c["floor"]**2+(.5/np.maximum(snr,.05))**2,1e9),dtype=torch.float32)
    s.th=s.draw(c["first"]); E0=None
    for g in range(1,GROUPS+1):
        s.n=3*g; E1=s.evidence()
        if E0 is not None: k,o=E1[0].shape[-1],E0[0].shape[-1]; H=torch.zeros_like(E1[0]); H[:,:o,:o]=E0[0]; h=torch.zeros_like(E1[1]); h[:,:o]=E0[1]; E0=(H,h)
        s.update(E0,E1); E0=E1; w=s.th[...,:3].numpy(); q=np.quantile(w,[.05,.25,.5,.75,.95],axis=1); out.append(np.concatenate([q.transpose(1,0,2),w.mean(1)[:,None]],1))
    out=np.stack(out,1); np.save(keep,out); return out      # search, groups, (5 quantiles + mean), 3 knobs
if __name__=="__main__":
    fr=(sys.argv[1:] or ["scaled"])[0]; R=rows(); print(len(R),"starts in",len({r[0] for r in R}),"series",flush=True); J=[(R[i:i+45],fr,sig,1+i) for sig in ("raw","corrected") for i in range(0,len(R),45)]; res=[]
    with ProcessPoolExecutor(7) as p:
        for k,o in enumerate(p.map(job,J)): res.append(o); print(k+1,"/",len(J),flush=True)
    n=len(J)//2; np.savez_compressed(f"outputs/deepfocus_jump/jump_{fr}.npz",series=np.array([r[0] for r in R]),best=-np.array([r[1] for r in R])/U,raw=np.concatenate(res[:n]),corrected=np.concatenate(res[n:])); print("saved")
