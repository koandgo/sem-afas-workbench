"""Learned-map search on several signals at once. Same rules and same search logic as local/two_settings.py ("known"), with
  * any number of signals per image instead of one, each with its own unknown level, error size and fall past the recorded range
  * maps from every sample recorded on another day, optionally stretched along the knobs (samples were recorded with different knob steps)
The search gets only signal values and refusals. All searches run to request 24; stopping is applied when scoring (two_settings.stop_at).

    ms_search.py NAME [key=value ...]      starts=12 (first n inner starts per sample) split=choose|score|all
"""
import sys,os,csv,json,time; sys.path[:0]=[".","scripts","local"]
from itertools import product
from pathlib import Path
import numpy as np, torch
from scipy.ndimage import map_coordinates
import ms_signals as S
R,N,FAR,W=10,21,20,41; H=N**3; IMAGES=24; DEV="cuda" if torch.cuda.is_available() else "cpu"
if DEV=="cuda": torch.cuda.set_per_process_memory_fraction(.85)
WHERE=np.stack(np.unravel_index(np.arange(H),(N,)*3),1)-R; AX=np.arange(W)-FAR
OUT=Path("outputs/model_search/runs"); OUT.mkdir(parents=True,exist_ok=True)
DEF=dict(signals="mix",k=3,kind="out",ridge=.3,temper=.5,switch=.5,nearer=.5,amps=(.75,1.,1.33),stretch=(1.,),flips=False,train="days",seed=0,starts=12,split="choose",size=4,images=IMAGES)
KEEP={3:1_500_000,4:800_000,6:400_000,9:200_000,14:80_000}

def bankmap(v,name):
    with np.load(f"outputs/baselines/bank/{v}.npz") as z: return np.log(np.maximum(z[name][2:-2,2:-2,2:-2].astype(float),1e-12))
class Signals:
    """Turns an image's measurements into the k numbers the search sees. Weights come from the training samples only."""
    def __init__(s,train,p):
        s.p=p; s.w=S.directions(train,p["kind"],p["k"],p["ridge"])[0] if p["signals"].startswith("mix") else None
    def field(s,v):
        a=[S.phi(v,s.p["kind"])@s.w] if s.w is not None else []
        a+=[bankmap(v,n)[...,None] for n in s.p["signals"].split("+") if n!="mix"]; return np.concatenate(a,-1)
def build(train,p):
    sig=Signals(train,p); F={u:sig.field(u) for u in train}; K=next(iter(F.values())).shape[-1]; c={u:(np.array(F[u].shape[:3])-1)//2 for u in train}
    edge=[]                                                                  # change over the last recorded step outward
    for u in train:
        for a in range(3):
            for e,i in ((0,1),(F[u].shape[a]-1,F[u].shape[a]-2)): x,y=list(c[u]),list(c[u]); x[a],y[a]=e,i; edge.append(F[u][tuple(x)]-F[u][tuple(y)])
    edge=np.array(edge); med=np.median(edge,0); gap=1.4826*np.median(np.abs(edge-med),0); fall=np.where(np.abs(med)>gap,med,0.)  # only keep a fall that is clearly there
    G=np.meshgrid(AX,AX,AX,indexing="ij"); lib,err,own=[],[],[]
    for u in train:
        g=F[u]-F[u][tuple(c[u])]
        for st in p["stretch"]:
            q=[x/st for x in G]; past=np.max([np.maximum(np.abs(x)-h,0) for x,h in zip(q,c[u])],0)
            m=np.stack([map_coordinates(g[...,k],[x+h for x,h in zip(q,c[u])],order=1,mode="nearest")+fall[k]*past for k in range(K)],-1); e=past[...,None]*gap
            for f in (product((1,-1),repeat=3) if p["flips"] else [(1,1,1)]):
                mf,ef=m[::f[0],::f[1],::f[2]].reshape(-1,K),e[::f[0],::f[1],::f[2]].reshape(-1,K)
                for a in p["amps"]: lib.append((mf*a).astype(np.float32)); err.append(ef.astype(np.float32)); own.append(S.DAY[u])
    lib,err,own=np.array(lib),np.array(err),np.array(own); rng=np.random.default_rng(0); grid=list(product((.03,.06,.1,.15,.2,.3,.45,.7),(0.,.1,.2,.3,.45))); scale=lib[:,:,:].std((0,1))
    total=np.zeros((K,len(grid)))
    for u in train:                                                         # error size that best explains each training sample from other days
        o=np.stack([rng.integers(n,size=25) for n in F[u].shape[:3]],1)-c[u]; y=F[u][tuple((o+c[u]).T)]-F[u][tuple(c[u])]; j=(o+FAR)@np.array([W*W,W,1]); t=own!=S.DAY[u]
        if not t.any(): t=np.array([True]*len(own))
        for k in range(K):
            m,e=lib[t][:,j,k],err[t][:,j,k]
            for i,(a,g) in enumerate(grid): v=(a*scale[k])**2+(g*m)**2+e**2; l=p["temper"]*(-.5*np.log(v)-.5*(y[:,k]-m)**2/v).sum(1); b=l.max(); total[k,i]+=b+np.log(np.exp(l-b).mean())
    fit=[grid[i] for i in total.argmax(1)]; sd=np.sqrt(np.array([a*s for (a,_),s in zip(fit,scale)])**2+(np.array([g for _,g in fit])*lib)**2+err**2).astype(np.float32)
    tops=np.array([F[u][tuple(c[u])] for u in train])
    return dict(sig=sig,lib=lib,sd=sd,level=tops.mean(0),level_sd=tops.std(0,ddof=1)*1.1,info=dict(fit=fit,fall=fall.tolist(),gap=gap.tolist(),level=tops.mean(0).tolist(),level_sd=tops.std(0).tolist()))

FLAT=torch.tensor(WHERE,device=DEV); cell=lambda x:((x[...,0]+R)*N+x[...,1]+R)*N+x[...,2]+R; off=lambda d:((d[...,0]+FAR)*W+d[...,1]+FAR)*W+d[...,2]+FAR
NEAR=torch.tensor(np.array(list(product((-1,0,1),repeat=3))),device=DEV); RING=torch.tensor(np.array([[s*k*(a==j) for j in range(3)] for a in range(3) for s in (1,-1) for k in (1,2,3,5,8)]),device=DEV)
BLOCK=torch.tensor(((WHERE+R)//3)@np.array([49,7,1]),device=DEV)
@torch.no_grad()
def batch(M,ask,starts,seed,p,extra=None):
    """ask(i, setting) -> k values, or None if not recorded. extra(i, asked, values) -> log weight per candidate (H) or None."""
    lib,sdl=M["tl"],M["ts"]; T,_,K=lib.shape; B=len(starts); start=np.array(starts); rows=torch.arange(B,device=DEV); gen=torch.Generator(device=DEV).manual_seed(seed)
    jit=torch.tensor(np.random.default_rng(seed).random(H)*4e-6,dtype=torch.float32,device=DEV); iv=torch.tensor(M["level_sd"]**-2.,dtype=torch.float32,device=DEV); lv=torch.tensor(M["level"],dtype=torch.float32,device=DEV)
    s0=torch.zeros(B,T*H,K,device=DEV); s1=torch.zeros_like(s0); s2=torch.zeros_like(s0); lg=torch.zeros(B,T*H,device=DEV); t_i=c_i=None
    seen,closed=(torch.zeros(B,H,dtype=torch.bool,device=DEV) for _ in range(2)); x=torch.zeros(B,3,dtype=torch.long,device=DEV); gone=torch.full((B,H),99.,device=DEV)
    log=[dict(asked=[],got=[],favourite=[],certainty=[],imaged=[]) for _ in range(B)]; tight=lambda a:torch.round(a*1e5)/1e5; vals=[[] for _ in range(B)]
    for n in range(1,p["images"]+1):
        xs=x.tolist(); y=[]
        for i in range(B):
            at=tuple(int(a) for a in start[i]+xs[i]); g=ask(i,at); log[i]["asked"].append(at); log[i]["got"].append(None if g is None else round(float(g[0]),4)); vals[i].append((tuple(xs[i]),g)); y.append(np.zeros(K) if g is None else g)
        ok=torch.tensor([v[-1][1] is not None for v in vals],device=DEV); yt=torch.tensor(np.array(y),dtype=torch.float32,device=DEV)-lv; here=cell(x); seen[rows,here]|=ok; closed[rows,here]|=~ok
        gone=torch.where(ok[:,None],torch.minimum(gone,(FLAT[None]-x[:,None]).abs().amax(2).float()),gone); d=off(x[:,None]-FLAT[None])
        if t_i is None: m,sd=(torch.stack([q[:,d[b]].reshape(T*H,K) for b in range(B)]).float() for q in (lib,sdl))
        else: at=d.gather(1,c_i); m,sd=lib[t_i,at].float(),sdl[t_i,at].float()
        f=ok[:,None,None].float(); pr=f/(sd*sd); r=yt[:,None]-m; s0+=pr; s1+=pr*r; s2+=pr*r*r; lg-=f[...,0]*torch.log(sd).sum(2); del m,sd,pr,r
        free=s0+iv; logp=p["temper"]*(lg-.5*(torch.log(free)+s2-s1**2/free).sum(2)); del free
        if extra is not None:
            e=torch.stack([extra(i,vals[i]) for i in range(B)]); logp+=e.repeat(1,T) if t_i is None else e.gather(1,c_i)
        logp.masked_fill_(closed.repeat(1,T) if t_i is None else closed.gather(1,c_i),-torch.inf); w=torch.exp(logp-logp.max(1,keepdim=True).values); del logp
        k=KEEP.get(n)
        if k and k<w.shape[1]:
            i=torch.stack([torch.topk(q,k,sorted=False).indices for q in w]); t_i,c_i=(i//H,i%H) if t_i is None else (t_i.gather(1,i),c_i.gather(1,i)); w,lg=w.gather(1,i),lg.gather(1,i); j=i[...,None].expand(-1,-1,K); s0,s1,s2=s0.gather(1,j),s1.gather(1,j),s2.gather(1,j)
        w/=w.sum(1,keepdim=True); pc=w.reshape(B,T,H).sum(1) if t_i is None else torch.zeros(B,H,device=DEV).scatter_add_(1,c_i,w)
        ans=(tight(pc)+jit).argmax(1); P=pc[rows,ans]; im=seen[rows,ans]
        for i,(o,q,z) in enumerate(zip(ans.tolist(),P.tolist(),im.tolist())): log[i]["favourite"].append(tuple(int(a) for a in start[i]+WHERE[o])); log[i]["certainty"].append(round(q,4)); log[i]["imaged"].append(int(z))
        if n==p["images"]: break
        shut=seen|closed; tops=torch.topk(tight(pc)+jit,12,dim=1).indices; hub=FLAT[ans]
        cand=torch.cat([(FLAT[tops][:,:,None]+NEAR).reshape(B,-1,3),hub[:,None]+RING,RING[None].expand(B,-1,-1)],1); inside=(cand.abs()<=R).all(2); cx=cell(cand.clamp(-R,R)); good=inside&~shut.gather(1,cx)
        Q=1500; i=torch.stack([torch.multinomial(q,Q,replacement=True,generator=gen) for q in (w if w.shape[1]<2**24 else w[:,:2**24])]); th,ch=(i//H,i%H) if t_i is None else (t_i.gather(1,i),c_i.gather(1,i)); j=i[...,None].expand(-1,-1,K); fr=s0.gather(1,j)+iv; sh=s1.gather(1,j)/fr
        C=cx.shape[1]; dx=off(FLAT[cx][:,:,None]-FLAT[ch][:,None]); tt=th[:,None].expand(-1,C,-1)
        wide=torch.exp(-(pc*torch.log(pc.clamp_min(1e-12))).sum(1))>200; gi=torch.where(wide[:,None],BLOCK[ch],ch); value=0
        u=torch.stack([torch.unique(q,return_inverse=True)[1] for q in gi]); U=int(u.max())+1; ui=u[:,None].expand(-1,C,-1); wc=torch.zeros(B,U,device=DEV).scatter_add_(1,u,torch.full(u.shape,1/Q,device=DEV))[:,None]
        for k in range(K):
            mu=lib[...,k][tt,dx].float()+sh[:,None,:,k]; va=sdl[...,k][tt,dx].float()**2+(1/fr)[:,None,:,k]
            wm=torch.zeros(B,C,U,device=DEV).scatter_add_(2,ui,mu/Q); mean,m2=mu.mean(2),(va+mu*mu).mean(2); bt=(wm**2/wc.clamp_min(1e-12)).sum(2)
            value=value+torch.log1p((bt-mean**2).clamp_min(0)/(m2-bt).clamp_min(1e-9))
        value=value*p["nearer"]**(gone.gather(1,cx)-1); choice=cx[rows,torch.where(good,tight(value)+jit[cx],-1e9).argmax(1)]; fav=torch.where(shut,-1.,tight(pc)+jit).argmax(1)
        x=FLAT[torch.where(((P>=p["switch"])&~im)|~good.any(1),fav,choice)]
    return log

def starts(split,n):
    keep=dict(choose=S.CHOOSE,score=S.SCORE,all=S.VS)[split]; D={v:[] for v in keep}
    for r in csv.DictReader(open("outputs/fixed_starts_inner.csv")):
        if r["volume_id"] in D and len(D[r["volume_id"]])<n: D[r["volume_id"]].append((int(r["order"]),(int(r["iz"]),int(r["ix"]),int(r["iy"]))))
    return D
def training(day,p):
    t=[u for u in S.VS if S.DAY[u]!=day]
    return [u for u in t if u in S.RASTER] if p["train"]=="raster" else t
def run(name,**kw):
    p={**DEF,**kw}; D=starts(p["split"],p["starts"]); f=OUT/f"{name}.jsonl"; done={(q["sample"],q["order"]) for q in map(json.loads,f.open())} if f.is_file() else set(); t0=time.time(); n=0
    for day in sorted({S.DAY[v] for v in D}):
        todo=[(v,o,a) for v in D if S.DAY[v]==day for o,a in D[v] if (v,o) not in done]
        if not todo: continue
        train=training(day,p); assert train and all(S.DAY[u]!=day for u in train); M=build(train,p); M["tl"],M["ts"]=(torch.tensor(M.pop(k).astype(np.float16),device=DEV) for k in ("lib","sd")); F={v:M["sig"].field(v) for v in {v for v,_,_ in todo}}
        if p.get("perturb"): F=perturb(F,p)
        for k in range(0,len(todo),p["size"]):
            part=todo[k:k+p["size"]]; ask=lambda i,a:F[part[i][0]][a] if all(0<=q<h for q,h in zip(a,F[part[i][0]].shape[:3])) else None
            L=batch(M,ask,[a for _,_,a in part],p["seed"]*1000+part[0][1],p)
            with f.open("a") as g:
                for (v,o,a),l in zip(part,L): g.write(json.dumps(dict(sample=v,order=o,start=a,best=[int(q) for q in (np.array(F[v].shape[:3])-1)//2],**l),separators=(",",":"))+"\n")
            n+=len(part)
        print(f"{name} day {day}: {n} searches, {time.time()-t0:.0f}s, fit {M['info']['fit']}",flush=True); del M; torch.cuda.empty_cache()
    return report([name],p["split"],p["starts"],p) if p["images"]==IMAGES else None
def stop_at(q,tau):
    n=len(q["asked"]); i=next((i for i in range(n) if q["imaged"][i] and q["certainty"][i]>=tau),n-1); return q["favourite"][i]==q["best"],i+1+(q["favourite"][i]!=q["asked"][i]),any(g is None for g in q["got"][:i+1]),q["best"] in q["asked"][:i+1]
def table(name,split,n,tau=.5):
    D=starts(split,n); f=OUT/f"{name}.jsonl" if "/" not in name else Path(name); Q={(q["sample"],q["order"]):q for q in map(json.loads,f.open())}
    return np.array([np.mean([stop_at(Q[v,o],tau) for o,_ in D[v]],0) for v in D])*(100,1,100,100)
def report(names,split,n,p=None,ref="outputs/two_settings/known_corrected.jsonl"):
    D=starts(split,n); b=table(ref,split,n); rng=np.random.default_rng(0); show=lambda t:f"{t[:,0].mean():5.1f} ± {t[:,0].std(ddof=1):4.1f}% in {t[:,1].mean():4.1f} ± {t[:,1].std(ddof=1):3.1f}"
    print(f"{'reference (current search, brightness out)':44s} {show(b)}")
    for m in names:
        for tau in (.5,.8):
            t=table(m,split,n,tau); d=t[:,0]-b[:,0]; q=np.percentile(d[rng.integers(len(d),size=(10000,len(d)))].mean(1),[2.5,97.5]); print(f"{m+' stop'+str(int(100*tau)):44s} {show(t)} | gain {d.mean():+.1f} ({q[0]:+.1f} to {q[1]:+.1f}) | best setting imaged {t[:,3].mean():.0f}%")
            if p is not None:
                g=Path("outputs/model_search/variants.csv"); new=not g.is_file()
                with g.open("a",newline="",encoding="utf-8") as h:
                    w=csv.writer(h); new and w.writerow("when name split starts_per_sample stop success_mean success_sd images_mean images_sd gain low high settings".split()); w.writerow([time.strftime("%H:%M"),m,split,n,tau,*np.round([t[:,0].mean(),t[:,0].std(ddof=1),t[:,1].mean(),t[:,1].std(ddof=1),d.mean(),*q],2),json.dumps({k:v for k,v in p.items()})])
        t=table(m,split,n); print("   low:",{v[4:]:(round(a),round(r)) for v,a,r in zip(D,t[:,0],b[:,0]) if min(a,r)<70},"(new, reference)",flush=True)
if __name__=="__main__":
    def val(a):
        try: return json.loads(a)
        except Exception: return a
    run(sys.argv[1],**{k:val(x) for k,x in (a.split("=",1) for a in sys.argv[2:])})
