"""Does following the same patch of the sample (removing image shift) make the sharpness score cleaner? Uses the best image's
patch for all images, which a real search couldn't do, so this is the most the idea could give."""
import sys,os; sys.path[:0]=[".","scripts","local"]; os.environ["OMP_NUM_THREADS"]="1"
import numpy as np, cv2, json
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr
from baselines import bench, guided_search as G
D6=[d for d in product((-1,0,1),repeat=3) if sum(map(abs,d))==1]
def lmin(img):
    b=cv2.GaussianBlur(img.astype(np.float32),(0,0),2); x,y=cv2.Sobel(b,cv2.CV_32F,1,0,ksize=3),cv2.Sobel(b,cv2.CV_32F,0,1,ksize=3); return x*x,x*y,y*y
def eig(t): a,b,c=(float(q.mean()) for q in t); return (a+c)/2-np.sqrt(((a-c)/2)**2+b*b)
def one(v):
    from sem_fastgym.oob_synth import GridImages
    cv2.setNumThreads(1); im=GridImages(bench.active().dataset,v); n=im.size; h=n[0]//2; I={p:im.image(tuple(int(a)-h for a in p)) for p in np.ndindex(*n)}; w=cv2.createHanningWindow((192,192),cv2.CV_32F)
    def prep(i): s=cv2.resize(i[:384,:384],(192,192),interpolation=cv2.INTER_AREA).astype(np.float32); return cv2.GaussianBlur(s,(0,0),1.5)-cv2.GaussianBlur(s,(0,0),12)
    S={p:prep(i) for p,i in I.items()}; rows=[]
    for p in I:
        for k in range(3):
            q=list(p); q[k]+=1; q=tuple(q)
            if q in I: (dx,dy),r=cv2.phaseCorrelate(S[p],S[q],w); rows.append((np.ravel_multi_index(p,n),np.ravel_multi_index(q,n),2*dx,2*dy,max(r,.01) if np.hypot(dx,dy)<20 else .01))
    R=np.array(rows); m=len(R); N=len(I); c=np.ravel_multi_index((h,)*3,n); sh=[]
    for k in (2,3):
        wt=R[:,4].copy()
        for _ in range(6):  # robust least squares over all next-door shifts
            A=coo_matrix((np.r_[wt,-wt,1],(np.r_[np.arange(m),np.arange(m),m],np.r_[R[:,1].astype(int),R[:,0].astype(int),c]))).tocsr(); x=lsqr(A,np.r_[wt*R[:,k],0])[0]; e=np.abs(x[R[:,1].astype(int)]-x[R[:,0].astype(int)]-R[:,k]); wt=R[:,4]/np.sqrt(1+(e/2)**2)
        sh.append(x)
    sh=np.stack(sh,1).reshape(*n,2); mg=int(min(90,np.ceil(np.percentile(np.abs(sh),98))+2)); full,fix,track=(np.zeros(n) for _ in range(3))
    for p,i in I.items():
        t=lmin(i); full[p]=eig(t); dx,dy=(int(np.clip(round(float(a)),-mg,mg)) for a in sh[p]); fix[p]=eig([q[mg:388-mg,mg:388-mg] for q in t]); track[p]=eig([q[mg+dy:388-mg+dy,mg+dx:388-mg+dx] for q in t])
    out={}
    for name,f in (('whole image',full),('same window',fix),('followed patch',track)):
        f=np.log(f); z=f[(h,)*3]; near=min(z-f[tuple(np.add((h,)*3,d))] for d in D6); g=np.pad(f,1,constant_values=-np.inf); pk=sum(all(f[p]>=g[tuple(np.add(p,d)+1)] for d in D6) for p in I)-1
        d2=[np.abs(np.diff(f,2,axis=k)).mean() for k in range(3)]; out[name]=(int(f.argmax()==c),float(near),pk,float(np.mean(d2)/f.std()))
    np.savez_compressed(f'outputs/baselines/shift_{v}.npz',shift=sh,track=track,fix=fix); return v,mg,float(np.median(np.hypot(*sh.reshape(-1,2).T))),float(np.hypot(*sh.reshape(-1,2).T).max()),out
if __name__=="__main__":
    R=[]
    with ProcessPoolExecutor(6) as pool:
        for r in pool.map(one,sorted(G.difficulty())): R.append(r); print(r[0],'shift median %.0f max %.0f px |'%(r[2],r[3]),{k:(x[0],round(x[1],3),x[2],round(x[3],3)) for k,x in r[4].items()},flush=True)
    for k in R[0][4]: q=np.array([r[4][k] for r in R]); print(f'{k:15s} peak at expert {int(q[:,0].sum())}/40 | median gap to next best {np.median(q[:,1]):.3f} | false peaks {int(q[:,2].sum())} | bumpiness {q[:,3].mean():.3f}')
    json.dump([(r[0],r[1],r[2],r[3],r[4]) for r in R],open('outputs/claude_agents/overlap.json','w'))
