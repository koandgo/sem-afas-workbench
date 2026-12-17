"""Control for deepfocus_finish: no model, always image the recorded setting closest to the sharpest one so far; stop after `k` misses in a row (k chosen to favour the control: every k is shown)."""
import sys; sys.path.insert(0,'local'); from deepfocus_finish import *
def near(P,y,tri,k):
    seen=list(tri); last=seen[-1]; miss=0
    while True:
        b=seen[int(np.argmax(y[seen]))]; C=[i for i in range(len(P)) if i not in seen]
        if len(seen)+2>LIMIT or miss>=k: return b,len(seen)+(b!=last)
        i=C[int(np.argmin(((P[C]-P[b])**2).sum(1)))]; miss=0 if y[i]>y[b] else miss+1; last=i; seen.append(i)
z=np.load("outputs/deepfocus_jump/spectra.npz"); S,A,K,X=z["series"],z["at"].astype(float),z["kind"],z["x"][:,0]
for sig in ("raw","corrected"):
    for k in (3,6,10,99):
        M=[]
        for t in sorted(set(S)):
            m=S==t; at,kd,x=A[m],K[m],X[m]; y=x[:,98]-(2*x[:,97] if sig=="corrected" else 0); u=np.flatnonzero(kd<2); P=(at[u,:3]+np.c_[at[u,3],np.zeros((len(u),2))])/U; Y=y[u]; foc=int(np.flatnonzero(kd[u]==1)[0]); key=[tuple(q) for q in at[u,:3]]; r=[]
            for q in sorted({key[i] for i in range(len(u)) if i!=foc}): tri=[[i for i in range(len(u)) if key[i]==q and at[u[i],3]==p and i!=foc][0] for p in (0,5000,-5000)]; b,n=near(P,Y,tri,k); r.append((100*(b==foc),n,100*(np.abs(P[b]).max()<=1)))
            M.append(np.mean(r,0))
        M=np.array(M); print(sig,"closest-first, stop after",k,"misses:",*[f"{M[:,j].mean():.1f} ± {M[:,j].std(ddof=1):.1f}" for j in range(3)],"(found %, images, within one step %)",flush=True)
