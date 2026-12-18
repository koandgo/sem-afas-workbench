"""Do images of one site move between knob settings? Shift and SIFT matching against the next-door and the best image."""
import sys,os; sys.path[:0]=[".","scripts","local"]; os.environ["OMP_NUM_THREADS"]="1"
import numpy as np, cv2
from concurrent.futures import ProcessPoolExecutor
from baselines import tables_open as T, bench
def one(v):
    from sem_fastgym.oob_synth import GridImages
    cv2.setNumThreads(1); im=GridImages(bench.active().dataset,v); n=im.size[0]//2; rng=np.random.default_rng(0); g=lambda p:cv2.GaussianBlur(im.image(p).astype(np.float32),(0,0),3); w=cv2.createHanningWindow((388,388),cv2.CV_32F); c=g((0,0,0)); far=[];near=[]
    for _ in range(40):
        p=rng.integers(-n,n+1,3); q=p.copy(); k=rng.integers(3); q[k]+=1 if q[k]<n else -1
        (dx,dy),r=cv2.phaseCorrelate(c,g(tuple(int(i) for i in p)),w); far.append((np.hypot(dx,dy),r)); (dx,dy),r=cv2.phaseCorrelate(g(tuple(int(i) for i in p)),g(tuple(int(i) for i in q)),w); near.append((np.hypot(dx,dy),r))
    S=cv2.SIFT_create(); m=[]
    k0,d0=S.detectAndCompute(im.image((0,0,0)),None)
    for p in ((1,0,0),(0,1,0),(2,0,0),(n,0,0)):
        k1,d1=S.detectAndCompute(im.image(p),None)
        if d1 is None or d0 is None or len(k1)<2: m.append((p,len(k1),0,0,0)); continue
        good=[a for a,b in cv2.BFMatcher().knnMatch(d1,d0,k=2) if a.distance<.75*b.distance]; dv=np.array([np.subtract(k0[a.trainIdx].pt,k1[a.queryIdx].pt) for a in good]).reshape(-1,2); sc=np.median([k1[a.queryIdx].size/k0[a.trainIdx].size for a in good]) if good else 0
        m.append((p,len(k1),len(good),round(float(np.hypot(*np.median(dv,0))),1) if len(good)>3 else None,round(float(sc),2)))
    return v,np.median([f[0] for f in far]),np.percentile([f[0] for f in far],90),np.median([f[0] for f in near]),np.median([f[1] for f in far]),len(k0),m
if __name__=="__main__":
    with ProcessPoolExecutor(6) as pool:
        for r in pool.map(one,[f'vol_{i:02d}' for i in (1,8,11,14,15,16,19,21,25,32,35,37,40)]): print(r[0],'shift to best px: median %.1f, 90%% %.1f | next door %.1f | match quality %.2f | keypoints at best %d |'%r[1:6],r[6],flush=True)
