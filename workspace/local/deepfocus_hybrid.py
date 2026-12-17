"""Is the blur formula worth keeping on DeepFocus?  Same starts, same images, limit 25, three ways to play:
  bayes3  start + its two focus probes, then the Bayesian search on sharpness
  jump3   the same three images, image the recorded setting nearest the formula's answer, then the Bayesian search
  bayes6 / jump6  the same with three more images at one random other recorded setting (where the formula first becomes accurate)
Also: distance of the formula's answer against the sharpest image among the same images."""
import sys,json; sys.path.insert(0,'local'); from deepfocus_finish import *; import deepfocus_jump as J
def job(a):
    sig,lo,hi=a; R=J.rows(); z=np.load("outputs/deepfocus_jump/spectra.npz"); S,A,K,X=z["series"],z["at"].astype(float),z["kind"],z["x"][:,0]; q=np.load("outputs/deepfocus_jump/jump_scaled.npz")[sig]; out=[]
    for n in range(lo,hi):
        t,o,r=R[n]; u=np.flatnonzero((S==t)&(K<2)); P=(A[u,:3]+np.c_[A[u,3],np.zeros((len(u),2))])/U; Y=(X[u,98]-(2*X[u,97] if sig=="corrected" else 0)).astype(float); at={int(g):i for i,g in enumerate(u)}; foc=int(np.flatnonzero(K[u]==1)[0]); st=np.array(o)/U; row=[]
        for m,g in ((3,0),(6,1)):
            tri=[at[int(i)] for i in r[:m]]; guess=st+q[n,g,2]; rest=[i for i in range(len(u)) if i not in tri]; hop=rest[int(np.argmin(((P[rest]-guess)**2).sum(1)))]
            for T in (tri,tri+[hop]): b,k=play((P,Y,0,T,"bayes",0)); row+=[100.*(b==foc),k,100.*(np.abs(P[b]).max()<=1)]
            row.append(100.*(hop==foc))
        for g in range(5): tri=[at[int(i)] for i in r[:3*(g+1)]]; b=tri[int(np.argmax(Y[tri]))]; row+=[np.abs(P[b]).max(),np.abs(st+q[n,g,2]).max()]
        out.append(row)
    return out
if __name__=="__main__":
    s=np.load("outputs/deepfocus_jump/jump_scaled.npz")["series"]; T=sorted(set(s)); save={}; rng=np.random.default_rng(0)
    with ProcessPoolExecutor(5) as p:
        for sig,nm in (("raw","left in"),("corrected","divided out")):
            M=np.array(sum(p.map(job,[(sig,i,min(i+27,len(s))) for i in range(0,len(s),27)]),[])); m=np.array([M[s==t].mean(0) for t in T]); save[sig]=m.tolist(); json.dump(dict(series=T,scores=save),open("outputs/deepfocus_jump/hybrid_scores.json","w")); f=lambda j:f"{m[:,j].mean():.1f} ± {m[:,j].std(ddof=1):.1f}"; print("\n"+nm)
            for k,(lab,j) in enumerate((("Bayesian from 3 images",0),("formula jump after 3, then Bayesian",3),("Bayesian from 6 images",7),("formula jump after 6, then Bayesian",10))): print(f"  {lab:38s} finds focused image {f(j)}% in {f(j+1)} images; within one step {f(j+2)}%")
            print(f"  the jump itself lands on the focused image: after 3 images {f(6)}%, after 6 {f(13)}%")
            for lab,a,b in (("after 3",3,0),("after 6",10,7),("jump after 6 vs Bayesian from 3",10,0)): d=m[:,[a,a+1]]-m[:,[b,b+1]]; c=np.percentile(d[rng.integers(len(d),size=(20000,len(d)))].mean(1),[2.5,97.5],axis=0); print(f"  jump minus no jump, {lab}: {d[:,0].mean():+.1f} ({c[0][0]:+.1f} to {c[1][0]:+.1f}) points, {d[:,1].mean():+.2f} ({c[0][1]:+.2f} to {c[1][1]:+.2f}) images")
            for g in range(5): print(f"  {3*(g+1):2d} images: sharpest so far is {f(14+2*g)} steps off (worst knob), formula {f(15+2*g)}")
