"""Robustness check: every recorded image gets its own random gain 0.7..1.0 and offset, rounded back to 8 bits, then is re-measured.
  gain     offset 0        (what dividing by mean brightness squared is meant to cancel)
  both     offset 0..40    (harder: an offset is not cancelled by that division)
Measures only what the finalists use: lmin1.5, hmin2, mean and the 137 spectrum features.   ms_perturb.py [workers]"""
import sys,os; sys.path[:0]=[".","local"]; os.environ["OMP_NUM_THREADS"]="1"
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
OUT=Path("outputs/model_search/perturbed")
def two(img):
    """lmin1.5, hmin2 exactly as in baselines/sharpness_bank.py"""
    import cv2; from baselines.sharpness_bank import _eig
    f=img.astype(np.float32); b=cv2.GaussianBlur(f,(0,0),1.5); gx,gy=(cv2.Sobel(b,cv2.CV_32F,*d,ksize=3) for d in ((1,0),(0,1))); a=_eig(float((gx*gx).mean()),float((gx*gy).mean()),float((gy*gy).mean()))[0]
    b=cv2.GaussianBlur(f,(0,0),2.); h=[cv2.Sobel(b,cv2.CV_32F,*d,ksize=3) for d in ((2,0),(1,1),(0,2))]; C=np.array([[float((p*q).mean()) for q in h] for p in h]); t=np.arange(16)*np.pi/16; u=np.stack([np.cos(t)**2,2*np.cos(t)*np.sin(t),np.sin(t)**2]); return a,float(np.einsum("it,ij,jt->t",u,C,u).min())
def build(v):
    import cv2; from sem_fastgym.oob_synth import GridImages; cv2.setNumThreads(1); sys.path.insert(0,"local/sem-afas-review"); import feat
    g=GridImages("data/sem_fastgym_v1",v); rng=np.random.default_rng(int(v[4:])); sh=tuple(g.size); D={f"{m}_{k}":np.zeros(sh+((137,) if k=="F" else ())) for m in ("plain","gain","both") for k in ("lmin1.5","hmin2","F")}
    for o in g.offsets():
        x=cv2.imread(str(g._files[o]),cv2.IMREAD_GRAYSCALE); a,b=rng.uniform(.7,1.),rng.uniform(0,40); i=tuple(int(p+h) for p,h in zip(o,g.half))
        for m,y in (("plain",x),("gain",a*x.astype(np.float32)),("both",a*x.astype(np.float32)+b)):
            y=np.clip(np.rint(y),0,255).astype(np.uint8); D[m+"_lmin1.5"][i],D[m+"_hmin2"][i]=two(y)
            if m!="plain": D[m+"_F"][i]=feat.extract(y)
            elif i==tuple(g.half): D[m+"_F"][i]=feat.extract(y)
    OUT.mkdir(parents=True,exist_ok=True); np.savez_compressed(OUT/f"{v}.npz",**D); return v
if __name__=="__main__":
    todo=[f"vol_{i:02d}" for i in range(1,41) if not (OUT/f"vol_{i:02d}.npz").is_file()]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv)>1 else 2) as p:
        for i,v in enumerate(p.map(build,todo)): print(i+1,"of",len(todo),v,flush=True)
