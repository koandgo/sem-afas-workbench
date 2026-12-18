"""Black level of every recorded image: unaltered, contrast-altered, contrast-plus-offset (same random changes as ms_perturb.py)."""
import sys,os; sys.path[:0]=[".","local"]; os.environ["OMP_NUM_THREADS"]="1"
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
OUT=Path("outputs/model_search/black")
def build(v):
    import cv2; from sem_fastgym.oob_synth import GridImages; from ms_black import black; cv2.setNumThreads(1)
    g=GridImages("data/sem_fastgym_v1",v); rng=np.random.default_rng(int(v[4:])); D={f"{m}_{k}":np.full(tuple(g.size),np.nan) for m in ("plain","gain","both") for k in ("black","mean")}
    for o in g.offsets():
        x=cv2.imread(str(g._files[o]),cv2.IMREAD_GRAYSCALE); a,b=rng.uniform(.7,1.),rng.uniform(0,40); i=tuple(int(p+h) for p,h in zip(o,g.half))
        for m,y in (("plain",x),("gain",a*x.astype(np.float32)),("both",a*x.astype(np.float32)+b)):
            y=np.clip(np.rint(y),0,255).astype(np.uint8); D[m+"_black"][i]=black(y)[0]; D[m+"_mean"][i]=y.mean()
    OUT.mkdir(parents=True,exist_ok=True); np.savez_compressed(OUT/f"{v}.npz",**D); return v
if __name__=="__main__":
    todo=[f"vol_{i:02d}" for i in range(1,41) if not (OUT/f"vol_{i:02d}.npz").is_file()]
    with ProcessPoolExecutor(3) as p:
        for i,v in enumerate(p.map(build,todo)): print(i+1,"of",len(todo),v,flush=True)
