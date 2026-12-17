import sys; sys.path.insert(0,'local'); from probe_jump_bayes import *
if __name__=="__main__":
    f=lambda m:f"{m[:,0].mean():5.1f} ± {m[:,0].std(ddof=1):4.1f}% in {m[:,1].mean():4.1f} ± {m[:,1].std(ddof=1):3.1f}"
    with ProcessPoolExecutor(7) as p:
        J=[(s,DEV,(.1,2,su,by),'a') for s in ('corrected','raw') for su in (.3,) for by in (3,5,6,8,10,12,15)]
        for j,r in zip(J,p.map(job,J)): print(f"{j[0]:9s} takes over after {j[2][3]} images at most: design {f(per([x[:4] for x in r],DEV))}",flush=True)
