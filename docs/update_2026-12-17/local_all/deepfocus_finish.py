"""The Bayesian finish, played for real on DeepFocus images: from a start and its +-5 um images, the same Gaussian process (same settings, nothing tuned) picks which RECORDED setting of that series to image next.
It stops when no unseen setting has more than a 10% chance of being sharper, or at 25 images.  Right = it ends on the expert's focused image, 1 of about 111-121 recorded settings.  It isn't told which one that is.
Also: how well sharpness alone finds best focus within each recorded focus sweep."""
import sys; sys.path.insert(0,"local"); import numpy as np; from concurrent.futures import ProcessPoolExecutor
from probe_jump_bayes import beat
U=np.array([2500.,625.,625.]); LIMIT=25
def play(a):
    P,y,n0,tri,how,seed=a; rng=np.random.default_rng(seed); seen=list(tri); last=seen[-1]
    while True:
        b=seen[int(np.argmax(y[seen]))]; C=[i for i in range(len(P)) if i not in seen]
        if len(seen)+2>LIMIT or not C: break
        if how=="random": i=int(rng.integers(len(C)))
        else:
            pr=beat(P[seen]-P[tri[0]],y[seen],P[C]-P[tri[0]],y[b]); i=int(np.argmax(pr))
            if pr[i]<.1: break
        last=C[i]; seen.append(last)
    return b,len(seen)+(b!=last)
def series(a):
    t,fr=a; z=np.load("outputs/deepfocus_jump/spectra.npz"); m=z["series"]==t; at=z["at"][m].astype(float); k=z["kind"][m]; x=z["x"][m][:,fr]; out={}
    for sig in ("raw","corrected"):
        y=x[:,98]-(2*x[:,97] if sig=="corrected" else 0); u=np.flatnonzero(k<2); P=(at[u,:3]+np.c_[at[u,3],np.zeros((len(u),2))])/U; Y=y[u]; foc=int(np.flatnonzero(k[u]==1)[0]); key=[tuple(q) for q in at[u,:3]]; R=[]
        for q in sorted({key[i] for i in range(len(u)) if i!=foc}):
            tri=[[i for i in range(len(u)) if key[i]==q and at[u[i],3]==p and i!=foc][0] for p in (0,5000,-5000)]
            for how in ("bayes","random"): b,n=play((P,Y,0,tri,how,len(R))); R.append((how=="bayes",b==foc,n,np.abs(P[b]).max(),np.abs(P[tri[0]]).max()))
        sw=[]
        for q in {key[i] for i in range(len(u)) if i!=foc}:
            i=np.array([j for j in range(len(u)) if key[j]==q and j!=foc]); d=at[u[i],0]+at[u[i],3]
            if d.min()<0<d.max() and len(i)>5: o=np.argsort(d); best=int(np.argmin(abs(d[o]))); sw.append((abs(int(np.argmax(Y[i][o]))-best)<=0,abs(int(np.argmax(Y[i][o]))-best)<=1))
        from scipy.stats import spearmanr
        out[sig]=dict(R=np.array(R,float),top=float((Y[np.arange(len(u))!=foc]<Y[foc]).all()),sweep=np.mean(sw,0) if sw else [np.nan]*2,nsw=len(sw),rho=spearmanr(Y,-np.linalg.norm(P,axis=1))[0],n=len(u))
    return t,out
if __name__=="__main__":
    fr={"scaled":0,"native":1}[(sys.argv[1:] or ["scaled"])[0]]; T=sorted(set(np.load("outputs/deepfocus_jump/spectra.npz")["series"]))
    with ProcessPoolExecutor(5) as p: A=dict(p.map(series,[(t,fr) for t in T]))
    f=lambda v:f"{np.nanmean(v):.1f} ± {np.nanstd(v,ddof=1):.1f}"; print("framing",fr,"|",len(T),"series | recorded settings per series",min(A[t]["raw"]["n"] for t in T),"to",max(A[t]["raw"]["n"] for t in T))
    for sig,nm in (("raw","left in"),("corrected","divided out")):
        for g,G in (("all",T),)+tuple((g,[t for t in T if t.split("/")[0]==g]) for g in ("defocus_series","defocus_series_v2","neural_tissue","tin_on_carbon")):
            m={h:np.array([(lambda r:(100*r[:,1].mean(),r[:,2].mean(),100*(r[:,3]<=1).mean()))(A[t][sig]["R"][A[t][sig]["R"][:,0]==h]) for t in G]) for h in (1,0)}; b,r=m[1],m[0]
            print(f"{nm:11s} {g:18s} {len(G):2d} series: Bayesian finds the focused image {f(b[:,0])}% in {f(b[:,1])} images, within one step {f(b[:,2])}% | random picks {f(r[:,0])}% in {f(r[:,1])} | focused is the sharpest in {100*np.mean([A[t][sig]['top'] for t in G]):.0f}% | sweep peak exact {f([100*A[t][sig]['sweep'][0] for t in G])}, within one image {f([100*A[t][sig]['sweep'][1] for t in G])} | rank agreement {f([A[t][sig]['rho'] for t in G])}")
