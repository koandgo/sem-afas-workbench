"""Every DeepFocus image (3 zips, read in place) -> the 8-direction x 12-ring spectrum the untrained search uses, plus log lmin2 and mean brightness.
Two framings fixed in advance: 'scaled' = whole height shrunk to 388 px (same share of the view as FASTGym, the main one), 'native' = centre 388 px at full detail."""
import os,re,sys,zipfile; os.environ["OMP_NUM_THREADS"]="1"
import numpy as np; from pathlib import Path; from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1]; sys.path[:0]=[str(ROOT),str(ROOT/"local/v3_run"),str(ROOT/"local")]
Z=[ROOT/"resources/deepfocus_dataset_0.zip",ROOT/"resources/deepfocus_dataset_2.zip",Path(r"C:\Users\koand\Downloads\deepfocus_dataset_1.zip")]
N=re.compile(r"series_(\d+)_def(-?\d+)_astx(-?\d+)_asty(-?\d+)_(base|pert(-?\d+))\.png$"); F={}
def one(a):
    import cv2; cv2.setNumThreads(1)
    from feat import extract
    from baselines.sharpness_bank import bank
    k,n=a; F.setdefault(k,None); F[k]=F[k] or zipfile.ZipFile(Z[k]); im=cv2.imdecode(np.frombuffer(F[k].read(n),np.uint8),0); h,w=im.shape; s=cv2.resize(im,(round(w*388/h),388),interpolation=cv2.INTER_AREA); x=(s.shape[1]-388)//2; out=[]
    for f in (np.ascontiguousarray(s[:,x:x+388]),np.ascontiguousarray(im[(h-388)//2:(h-388)//2+388,(w-388)//2:(w-388)//2+388])): e=extract(f); out.append(np.r_[e[20:116],e[135]+e[136]-np.log(388**2),np.log(f.mean()),lmin(f)])
    return np.array(out,np.float32)
def lmin(f):
    from deepfocus_lmin import lmin2; return np.log(lmin2(f)+1e-12)
if __name__=="__main__":
    jobs,meta=[],[]
    for k,z in enumerate(Z):
        for n in sorted(zipfile.ZipFile(z).namelist()):
            if not n.endswith(".png"): continue
            s="/".join(n.split("/")[-3:-1]); m=N.search(n)
            if m: meta.append((s,int(m[2]),int(m[3]),int(m[4]),0 if m[5]=="base" else int(m[6]),0))
            elif n.endswith("_focused.png"): meta.append((s,0,0,0,0,1))
            elif n.endswith("_focused_after.png"): meta.append((s,0,0,0,0,2))
            else: continue
            jobs.append((k,n))
    print(len(jobs),"images",flush=True); X=[]
    with ProcessPoolExecutor(6) as p:
        for i,x in enumerate(p.map(one,jobs,chunksize=8)):
            X.append(x)
            if i%1000==999: print(i+1,flush=True)
    X=np.array(X); (ROOT/"outputs/deepfocus_jump").mkdir(exist_ok=True); np.savez_compressed(ROOT/"outputs/deepfocus_jump/spectra.npz",series=np.array([m[0] for m in meta]),at=np.array([m[1:5] for m in meta]),kind=np.array([m[5] for m in meta]),x=X); print("saved",X.shape)
