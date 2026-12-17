"""Second, separate version of the finish: keeps the literal list of requested settings and counts it. Sharpness is read straight from the score files by grid index."""
import sys; sys.path.insert(0,'local'); import json,numpy as np; import probe_jump_finish as F
def grid(v,sig): z=np.load(f"outputs/baselines/bank/vol_{v:02d}.npz"); return z['lmin2' if sig=='raw' else 'lmin2_mean'][2:-2,2:-2,2:-2]
def run(q,g):
    mid=np.array(g.shape)//2; s0=np.array(q['start'])+mid; ask=[]; val={}; on=None
    def image(x):
        nonlocal on; ask.append(x); p=s0+x
        if (p<0).any() or (p>=g.shape).any(): val[x]=None
        else: val[x]=float(g[tuple(p)]); on=x
    for e in q['trail']:
        image(tuple(e[:3])); assert (val[ask[-1]] is not None)==bool(e[3])
        if len(e)>4:
            fav=tuple(e[4][:3]); sure=val.get(fav) is not None and e[4][3]>=.3 and len(ask)+(fav!=on)<=25
            if sure or len(ask)>=12: break
    ok={x:y for x,y in val.items() if y is not None}; here=max(ok,key=ok.get)
    while True:
        steps=[]
        for k in range(3):
            for d in (1,-1): steps.append((-(fav[k]-here[k])*d,k,d))
        for _,k,d in sorted(steps,key=lambda t:t[:2]):
            x=list(here); x[k]+=d; x=tuple(x)
            if x not in val:
                if len(ask)>=24: return here,ask,on,mid,s0
                image(x)
            if val[x] is not None and val[x]>val[here]: here=x; break
        else: return here,ask,on,mid,s0
bad=0
for sig in ('corrected','raw'):
    S=F.sharp(sig); G={v:grid(v,sig) for v in range(1,41)}; R=[]
    for q in map(json.loads,open(f"{F.D}/{sig}_a.jsonl")):
        h,ask,on,mid,s0=run(q,G[q['vol']]); twice=[x for x in set(ask) if ask.count(x)>1]; assert all(min(s0+x)<0 or max(s0+x-G[q['vol']].shape)>=0 for x in twice),(q['vol'],twice); waste=globals().setdefault('W',[]); waste.append(len(ask)-len(set(ask))); n=len(ask)+(h!=on); r=bool((s0+h==mid).all()); R.append((q['vol'],r,n)); a=F.replay(q,S,.3,12); bad+=(a[0]!=r) or (a[1]!=n)
    v=np.array(R,float); m=np.array([v[v[:,0]==k][:,1:].mean(0) for k in range(1,41)])*(100,1); print(sig,np.round(m.mean(0),1),'±',np.round(m.std(0,ddof=1),1),'max images',int(v[:,2].max()))
print('searches that disagree between the two versions:',bad)
print('repeat requests of an already refused setting: in',sum(w>0 for w in W),'of',len(W),'searches,',round(sum(W)/len(W),2),'images per search on average')
