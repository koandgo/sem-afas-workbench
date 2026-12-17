"""Same Bayesian finish on DeepFocus with the step made half or twice as large (what the GP calls one step), and with the full-detail framing.  Saves every per-series score."""
import sys,json; sys.path.insert(0,'local'); import deepfocus_finish as D; from deepfocus_finish import *
def one(a):
    t,fr,sig,sc=a; z=np.load("outputs/deepfocus_jump/spectra.npz"); m=z["series"]==t; at=z["at"][m].astype(float); k=z["kind"][m]; x=z["x"][m][:,fr]; y=x[:,98]-(2*x[:,97] if sig=="corrected" else 0); u=np.flatnonzero(k<2); P0=(at[u,:3]+np.c_[at[u,3],np.zeros((len(u),2))])/U; P=P0/np.array(sc); Y=y[u]; foc=int(np.flatnonzero(k[u]==1)[0]); key=[tuple(q) for q in at[u,:3]]; r=[]
    for q in sorted({key[i] for i in range(len(u)) if i!=foc}): tri=[[i for i in range(len(u)) if key[i]==q and at[u[i],3]==p and i!=foc][0] for p in (0,5000,-5000)]; b,n=play((P,Y,0,tri,"bayes",0)); r.append((100*(b==foc),n,100*(np.abs(P0[b]).max()<=1)))
    return np.mean(r,0).tolist()
if __name__=="__main__":
    T=sorted(set(np.load("outputs/deepfocus_jump/spectra.npz")["series"])); out={}
    with ProcessPoolExecutor(4) as p:
        for nm,fr,sc in [c for c in (("as planned",0,(1,1,1)),("step half as big",0,(.5,.5,.5)),("step twice as big",0,(2,2,2)),("stigmator step twice as big",0,(1,2,2)),("stigmator step half as big",0,(1,.5,.5)),("full-detail framing",1,(1,1,1))) if not sys.argv[1:] or c[0] in sys.argv[1:]]:
            for sig in ("raw","corrected"): M=np.array(list(p.map(one,[(t,fr,sig,sc) for t in T]))); out[f"{sig}, {nm}"]=M.tolist(); print(f"{sig:9s} {nm:28s} finds focused image {M[:,0].mean():.1f} ± {M[:,0].std(ddof=1):.1f}% in {M[:,1].mean():.1f} ± {M[:,1].std(ddof=1):.1f}; within one step {M[:,2].mean():.1f} ± {M[:,2].std(ddof=1):.1f}%",flush=True)
    json.dump(dict(series=T,scores=out),open("outputs/deepfocus_jump/finish_scores.json","w"))
