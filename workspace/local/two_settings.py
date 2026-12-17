"""Two honest settings, recorded images only, scored on outputs/fixed_starts_100.csv.

  known  learns from other samples, but only ones recorded on other days than the test sample
  new    learns nothing from any sample: 1,024 general peak shapes drawn from the ranges in SHAPES below

The search gets the start's score and the score of each setting it asks for. It never gets a name, date, grid size
or edge. Every setting within 10 steps of the start on each knob is equally likely at first. Asking for a setting
that was not recorded costs one image and rules out that one setting, nothing else.

A search may ask for 24 settings, the start included. The official simulator only lets a search stop where it currently
is, so one more image is charged when the answer is not the last setting imaged; that keeps the total within 25.

Every search runs to the last request and is saved with its favourite and certainty after each one, so any stopping
rule can be scored later without rerunning.   two_settings.py run SETTING SIGNAL FIRST LAST   |   two_settings.py report
"""
import sys,os,csv,json,gzip,time; sys.path[:0]=[".","scripts","local"]
from functools import lru_cache
from itertools import product
from pathlib import Path
import numpy as np, torch
from baselines import bench, guided_search as G

R,N,FAR,W=10,21,20,41; H=N**3; IMAGES=24; DEV="cuda" if torch.cuda.is_available() else "cpu"
if DEV=="cuda": torch.cuda.set_per_process_memory_fraction(.85)  # fail and tidy up instead of spilling into slow shared memory
WHERE=np.stack(np.unravel_index(np.arange(H),(N,)*3),1)-R; OFF=np.stack(np.unravel_index(np.arange(W**3),(W,)*3),1)-FAR
OUT=Path("outputs/two_settings"); SIGNAL=dict(raw="lmin2",corrected="lmin2_mean"); VS=[f"vol_{i:02d}" for i in range(1,41)]
DAYS=((1,7),(8,13),(14,15),(16,17),(18,24),(25,31),(32,40)); DAY={f"vol_{i:02d}":k for k,(a,b) in enumerate(DAYS) for i in range(a,b+1)}
# Fixed in advance. TEMPER and SWITCH are carried over from earlier work that used 20 of these samples.
TEMPER,SWITCH,SCALES=.5,.5,(.75,1.,1.33)
# A far setting may not exist, so a candidate's value is halved for each step (largest knob change) beyond the first from
# the nearest setting already imaged in this search. It only orders requests; it says nothing about where the best setting
# is. Added after the first 30 searches spent most of their images on refused settings 5 to 8 steps away.
NEARER=float(os.environ.get("NEARER",.5)); TAG="" if NEARER==.5 else f"_nearer{NEARER:g}"  # other values are sensitivity runs only, saved apart
SHAPES=dict(width=(.5,8.),power=(.5,3.),tilt=(-1.,1.),noise=(.03,.3),grow=(.05,.5),level_sd=5.)
KEEP={3:3_000_000,4:1_500_000,6:500_000,9:200_000,14:80_000}

@lru_cache(maxsize=None)
def score(v,signal):
    """Log score on the recorded settings only."""
    with np.load(f"outputs/baselines/bank/{v}.npz") as z: return np.log(np.maximum(z[SIGNAL[signal]][2:-2,2:-2,2:-2].astype(float),1e-12))
best=lambda v:tuple(int(a) for a in G.center(v))

# ---------------------------------------------------------------- known: maps and every number from other-day samples
@lru_cache(maxsize=None)
def edge_falls(u,signal):
    """Fall of the log score over the last recorded step outward, along each knob in both directions."""
    f,c=score(u,signal),best(u); r=[]
    for a in range(3):
        for end,inner in ((0,1),(f.shape[a]-1,f.shape[a]-2)): i,j=list(c),list(c); i[a],j[a]=end,inner; r.append(f[tuple(j)]-f[tuple(i)])
    return r
def maps(u,signal,fall,gap):
    """The sample's log score around its best setting, and how unsure it is past the recorded range."""
    f,c=score(u,signal),best(u); g=np.pad(f,[(FAR-a,FAR-(n-1-a)) for a,n in zip(c,f.shape)],mode="edge")-f[c]
    d=np.abs(np.arange(W)-FAR); b=[np.maximum(d-a,0) for a in c]; past=np.maximum(np.maximum(b[0][:,None,None],b[1][None,:,None]),b[2][None,None]); return g-fall*past,gap*past
def known(v,signal):
    fold=next(f for f in bench.active().plan()["folds"] if v in f["val"]); train=[u for u in fold["train"] if DAY[u]!=DAY[v]]
    falls=np.concatenate([edge_falls(u,signal) for u in train]); fall,gap=max(float(np.median(falls)),0.),float(1.4826*np.median(np.abs(falls-np.median(falls))))
    M={u:maps(u,signal,fall,gap) for u in train}; rng=np.random.default_rng(0); pts={}
    for u in train: n=np.array(score(u,signal).shape); pts[u]=np.stack([rng.integers(k,size=25) for k in n],1)
    grid=list(product((.05,.1,.15,.2,.3,.4,.6),(.02,.05,.1,.15,.2,.3,.4))); total=np.zeros(len(grid))
    Ma,Me=(np.stack([M[u][k] for u in train]).astype(np.float32) for k in (0,1)); day=np.array([DAY[u] for u in train])
    for u in train:  # which error size best explains each training sample from the ones recorded on other days?
        o=pts[u]-np.array(best(u)); y=score(u,signal)[tuple(pts[u].T)]-score(u,signal)[best(u)]; w=np.flatnonzero(day!=DAY[u])
        i=np.stack([o*s+FAR for s in product((1,-1),repeat=3)]); m0,e=(a[w][:,i[...,0],i[...,1],i[...,2]] for a in (Ma,Me)); m=(m0[...,None,:]*np.array(SCALES)[:,None]).reshape(-1,len(y)); e=np.repeat(e[:,:,None],len(SCALES),2).reshape(-1,len(y))
        for k,(a,g) in enumerate(grid): q=a*a+(g*m)**2+e**2; l=TEMPER*(-.5*np.log(q)-.5*(y-m)**2/q).sum(1); t=l.max(); total[k]+=t+np.log(np.exp(l-t).mean())
    noise,grow=grid[int(total.argmax())]; tops=np.array([score(u,signal)[best(u)] for u in train]); lib,sd=[],[]
    for u in train:
        g,e=M[u]
        for s in product((1,-1),repeat=3):
            a,b=g[::s[0],::s[1],::s[2]].ravel(),e[::s[0],::s[1],::s[2]].ravel()
            for k in SCALES: lib.append(a*k); sd.append(np.sqrt(noise**2+(grow*a*k)**2+b**2))
    return dict(lib=lib,sd=sd,level=float(np.median(tops)),level_sd=float(tops.std(ddof=1)),info=dict(train=train,fall=fall,gap=gap,noise=noise,grow=grow))

# ---------------------------------------------------------------- new: general peak shapes, nothing measured
def new(count=1024):
    """score = -power * log(1 + distance^2), with an unknown width per knob, an optional lean of focus with each
    stigmator, and either round blur (root of squares) or focus blur plus astigmatism (the worst direction)."""
    from scipy.stats import qmc
    q=qmc.Sobol(10,seed=0).random(count); span=lambda x,r:np.exp(np.log(r[0])+x*np.log(r[1]/r[0])); S=SHAPES; lib,sd=[],[]
    for r in q:
        w=span(r[:3],S["width"]); t=(S["tilt"][0]+r[3:5]*(S["tilt"][1]-S["tilt"][0]))*(r[8]<.5); f=np.abs(OFF[:,0]-OFF[:,1:]@t)/w[0]; a=np.hypot(OFF[:,1]/w[1],OFF[:,2]/w[2])
        m=-span(r[5],S["power"])*np.log1p(f*f+a*a if r[9]<.5 else (f+a)**2); n,g=span(r[6],S["noise"]),span(r[7],S["grow"]); lib.append(m); sd.append(np.sqrt(n*n+(g*m)**2))
    return dict(lib=lib,sd=sd,level=None,level_sd=S["level_sd"],info=dict(shapes=count,ranges=S))

# ---------------------------------------------------------------- the search, the same for both
FLAT=torch.tensor(WHERE,device=DEV); cell=lambda x:((x[...,0]+R)*N+x[...,1]+R)*N+x[...,2]+R; off=lambda d:((d[...,0]+FAR)*W+d[...,1]+FAR)*W+d[...,2]+FAR
NEAR=torch.tensor(np.array(list(product((-1,0,1),repeat=3))),device=DEV); RING=torch.tensor(np.array([[s*k*(a==j) for j in range(3)] for a in range(3) for s in (1,-1) for k in (1,2,3,5,8)]),device=DEV)
BLOCK=torch.tensor(((WHERE+R)//3)@np.array([49,7,1]),device=DEV)
@torch.no_grad()
def batch(model,ask,starts,seed):
    """ask(i, setting) -> log score or None if that setting was not recorded. Returns the full record of each search."""
    lib,sdl=model["lib"],model["sd"]; T,B=len(lib),len(starts); start=np.array(starts); rows=torch.arange(B,device=DEV); gen=torch.Generator(device=DEV).manual_seed(seed)
    jit=torch.tensor(np.random.default_rng(seed).random(H)*4e-6,dtype=torch.float32,device=DEV); s=torch.zeros(3,B,T*H,device=DEV); lg=torch.zeros(B,T*H,device=DEV); t_i=c_i=None
    seen,closed=(torch.zeros(B,H,dtype=torch.bool,device=DEV) for _ in range(2)); x=torch.zeros(B,3,dtype=torch.long,device=DEV); first=[None]*B; gone=torch.full((B,H),99.,device=DEV); iv=model["level_sd"]**-2
    log=[dict(asked=[],got=[],favourite=[],certainty=[],imaged=[]) for _ in range(B)]; tight=lambda a:torch.round(a*1e5)/1e5
    for n in range(1,IMAGES+1):
        xs=x.tolist(); y=[]
        for i in range(B):
            at=tuple(int(a) for a in start[i]+xs[i]); g=ask(i,at); log[i]["asked"].append(at); log[i]["got"].append(None if g is None else round(g,4))
            if first[i] is None: first[i]=g if model["level"] is None else model["level"]
            y.append(None if g is None else g-first[i])
        ok=torch.tensor([g is not None for g in y],device=DEV); yt=torch.tensor([g or 0. for g in y],dtype=torch.float32,device=DEV); here=cell(x); seen[rows,here]|=ok; closed[rows,here]|=~ok; gone=torch.where(ok[:,None],torch.minimum(gone,(FLAT[None]-x[:,None]).abs().amax(2).float()),gone)
        d=off(x[:,None]-FLAT[None])
        if t_i is None: m,sd=(q[:,d.reshape(-1)].reshape(T,B,H).permute(1,0,2).reshape(B,-1).float() for q in (lib,sdl))
        else: at=d.gather(1,c_i); m,sd=lib[t_i,at].float(),sdl[t_i,at].float()
        f=ok[:,None].float(); p=f/(sd*sd); r=yt[:,None]-m; s[0]+=p; s[1]+=p*r; s[2]+=p*r*r; lg-=f*torch.log(sd); del m,sd,p,r
        free=s[0]+iv; logp=TEMPER*(lg-.5*torch.log(free)-.5*(s[2]-s[1]**2/free)); del free
        logp.masked_fill_(closed.repeat(1,T) if t_i is None else closed.gather(1,c_i),-torch.inf); w=torch.exp(logp-logp.max(1,keepdim=True).values); del logp
        k=KEEP.get(n)
        if k and k<w.shape[1]:
            i=torch.stack([torch.topk(q,k,sorted=False).indices for q in w]); t_i,c_i=(i//H,i%H) if t_i is None else (t_i.gather(1,i),c_i.gather(1,i)); w,lg=w.gather(1,i),lg.gather(1,i); s=torch.stack([q.gather(1,i) for q in s])
        w/=w.sum(1,keepdim=True); pc=w.reshape(B,T,H).sum(1) if t_i is None else torch.zeros(B,H,device=DEV).scatter_add_(1,c_i,w)
        ans=(tight(pc)+jit).argmax(1); P=pc[rows,ans]; im=seen[rows,ans]
        for i,(o,q,z) in enumerate(zip(ans.tolist(),P.tolist(),im.tolist())): log[i]["favourite"].append(tuple(int(a) for a in start[i]+WHERE[o])); log[i]["certainty"].append(round(q,4)); log[i]["imaged"].append(int(z))
        if n==IMAGES: break
        # Next setting: the favourite once it is likelier than not, otherwise where the remaining guesses disagree most.
        shut=seen|closed; tops=torch.topk(tight(pc)+jit,12,dim=1).indices; hub=torch.where((yt>-1e9)[:,None],FLAT[ans],x)
        cand=torch.cat([(FLAT[tops][:,:,None]+NEAR).reshape(B,-1,3),hub[:,None]+RING,RING[None].expand(B,-1,-1)],1); inside=(cand.abs()<=R).all(2); cx=cell(cand.clamp(-R,R)); good=inside&~shut.gather(1,cx)
        i=torch.stack([torch.multinomial(q,3000,replacement=True,generator=gen) for q in w]); th,ch=(i//H,i%H) if t_i is None else (t_i.gather(1,i),c_i.gather(1,i)); fr=s[0].gather(1,i)+iv; sh=s[1].gather(1,i)/fr
        K=cx.shape[1]; dx=off(FLAT[cx][:,:,None]-FLAT[ch][:,None]); tt=th[:,None].expand(-1,K,-1); raw=lib[tt,dx].float(); mu=raw+sh[:,None]; va=sdl[tt,dx].float()**2+(1/fr)[:,None]
        wide=torch.exp(-(pc*torch.log(pc.clamp_min(1e-12))).sum(1))>200; gi=torch.where(wide[:,None],BLOCK[ch],ch)[:,None].expand(-1,K,-1)  # many settings left: compare 3x3x3 blocks
        wm=torch.zeros(B,K,H,device=DEV).scatter_add_(2,gi,mu/3000); wc=torch.zeros(B,H,device=DEV).scatter_add_(1,gi[:,0],torch.full_like(mu[:,0],1/3000))[:,None]
        mean,m2=mu.mean(2),(va+mu*mu).mean(2); between=(wm**2/wc.clamp_min(1e-12)).sum(2); value=(between-mean**2).clamp_min(0)/(m2-between).clamp_min(1e-9)*NEARER**(gone.gather(1,cx)-1); del wm
        choice=cx[rows,torch.where(good,tight(value)+jit[cx],-1e9).argmax(1)]; fav=torch.where(shut,-1.,tight(pc)+jit).argmax(1)
        nxt=torch.where(((P>=SWITCH)&~im)|~good.any(1),fav,choice); x=FLAT[nxt]
    return log

def fixed(first,last):
    S={v:[] for v in VS}
    for r in csv.DictReader(open("outputs/fixed_starts_100.csv")):
        if first<=int(r["order"])<=last: S[r["volume_id"]].append((int(r["order"]),(int(r["iz"]),int(r["ix"]),int(r["iy"]))))
    return S
def run(setting,signal,first,last,size=4):
    while TAG and Path("outputs/run-logs/gpu_hold").exists(): time.sleep(5)  # sensitivity runs wait while someone else needs the GPU
    S=fixed(first,last); p=OUT/f"{setting}_{signal}{TAG}.jsonl"; done=set()
    if p.is_file():
        for l in p.open(): q=json.loads(l); done.add((q["sample"],q["order"]))
    groups={}
    for v in VS: groups.setdefault(next(f["fold"] for f in bench.active().plan()["folds"] if v in f["val"])*10+DAY[v] if setting=="known" else 0,[]).append(v)
    t0=time.time(); n=0
    for vs in groups.values():
        todo=[(v,o,a) for v in vs for o,a in S[v] if (v,o) not in done]
        if not todo: continue
        M=known(vs[0],signal) if setting=="known" else new()
        for v in vs: assert setting=="new" or all(DAY[u]!=DAY[v] and u!=v for u in M["info"]["train"])
        with (OUT/"models.jsonl").open("a") as f: f.write(json.dumps(dict(setting=setting,signal=signal,samples=vs,level=M["level"],level_sd=M["level_sd"],**M["info"]))+"\n")
        M["lib"],M["sd"]=(torch.tensor(np.array(M[k],np.float16)).to(DEV) for k in ("lib","sd"))
        for k in range(0,len(todo),size):
            part=todo[k:k+size]; F=[score(v,signal) for v,_,_ in part]; ask=lambda i,a:float(F[i][a]) if all(0<=q<h for q,h in zip(a,F[i].shape)) else None
            L=batch(M,ask,[a for _,_,a in part],seed=part[0][1])
            with p.open("a") as f:
                for (v,o,a),l in zip(part,L): f.write(json.dumps(dict(sample=v,order=o,start=a,best=best(v),**l),separators=(",",":"))+"\n")
            n+=len(part)
            if k//size%25==0 or k+size>=len(todo): print(f"{setting} {signal} {n} searches, {time.time()-t0:.0f}s, {vs[0]}..",flush=True)
        del M
        if DEV=="cuda": torch.cuda.empty_cache()
    print(f"{setting} {signal} done: {n} new searches in {(time.time()-t0)/60:.1f} min",flush=True)

# ---------------------------------------------------------------- scoring
STOP=.5  # the normal stopping point since 2026-12-16 (was .8): same success, 2 to 3 fewer images
def stop_at(q,tau=STOP):
    """Stop at the first image where the favourite was imaged and is at least tau certain, or after 24 requests.
    (right, images charged, certainty, any refused, share refused, stopped because sure, returned, requests)"""
    n=min(IMAGES,len(q["asked"])); sure=[z and p>=tau for p,z in zip(q["certainty"][:n],q["imaged"])]; sure=[bool(a) for a in sure]; i=sure.index(True) if True in sure else n-1
    out=[g is None for g in q["got"][:i+1]]; back=q["favourite"][i]!=q["asked"][i]
    return q["favourite"][i]==q["best"],i+1+back,q["certainty"][i],any(out),np.mean(out),sure[i],back,i+1
NUM=np.arange(1,41); GROUPS={"all":NUM>0,"1-13":NUM<=13,"14-40":NUM>=14,"no 14,16,17":~np.isin(NUM,(14,16,17))}
def ci(d): b=d[np.random.default_rng(0).integers(len(d),size=(5000,len(d)))].mean(1); return np.percentile(b,[2.5,97.5])
def rl(starts):
    d=json.load(open("outputs/claude_agents/real_use_rl.json")); want={v:{o for o,_ in s} for v,s in starts.items()}; dac={}
    for r in csv.DictReader(open("outputs/fixed_starts_100.csv")): dac[r["volume_id"],int(r["focus_dac"]),int(r["stig_x_dac"]),int(r["stig_y_dac"])]=int(r["order"])
    T={}
    for m in ("open","block"):
        by={v:[] for v in VS}
        for s,v,a,o,n,k in d[m]:
            j=dac.get((v,*a))
            if j is not None and j in want[v]: by[v].append((o=="ok",n,k>0,k/n))
        assert all(len(by[v])==3*len(starts[v]) for v in VS); T[m]=np.array([np.mean(np.array(by[v],float),0) for v in VS])
    return T
show=lambda t:" | ".join(f"{g} {100*t[m,0].mean():.1f} ± {100*t[m,0].std(ddof=1):.1f} % in {t[m,1].mean():.1f} ± {t[m,1].std(ddof=1):.1f}" for g,m in GROUPS.items())
def report(first=1,last=100):
    S=fixed(first,last); B=rl(S); n=sum(map(len,S.values())); J={}; print(f"starts {first} to {last} of each sample, {n} in all. success % / images")
    for m,t in (("RL as published","open"),("RL with refusals","block")): print(f"{m:28s} {show(B[t])} | images outside {100*B[t][:,3].mean():.1f}%")
    for setting,signal in product(("known","new"),("raw","corrected")):
        p=OUT/f"{setting}_{signal}{TAG}.jsonl"
        if not p.is_file(): continue
        Q={(q["sample"],q["order"]):q for q in map(json.loads,p.open())}
        if any((v,o) not in Q for v in VS for o,_ in S[v]): print(setting,signal,"unfinished"); continue
        for tau in (STOP,.8,.9):
            rows={v:[stop_at(Q[v,o],tau) for o,_ in S[v]] for v in VS}; t=np.array([np.mean(np.array(rows[v],float),0) for v in VS]); e=[]
            for b in ("open","block"): x=t[:,0]-B[b][:,0]; lo,hi=ci(x); e.append(f"{100*x.mean():+.1f} ({100*lo:+.0f} to {100*hi:+.0f})")
            sure=[r for v in VS for r in rows[v] if r[5]]; ret=np.mean([r[6] for v in VS for r in rows[v]]); asks=np.mean([r[7] for v in VS for r in rows[v]]); print(f"{setting+' '+signal+' stop'+str(int(tau*100)):28s} {show(t)} | vs RL published {e[0]}, with refusals {e[1]} | outside: {100*t[:,3].mean():.0f}% of searches, {100*t[:,4].mean():.1f}% of images | stopped sure {100*len(sure)/n:.0f}%, then right {100*np.mean([r[0] for r in sure] or [0]):.0f}% | returned {100*ret:.0f}%, {asks:.1f} images without the return")
            J[f"{setting} {signal} stop{int(tau*100)}"]=dict(starts=n,per={v:[float(t[i,0]),float(t[i,1])] for i,v in enumerate(VS)})
    return J
if __name__=="__main__":
    if sys.argv[1]=="run": run(sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]))
    else:
        J=report(*map(int,sys.argv[2:4]))
        if sys.argv[-1]=="save":
            o=Path("outputs/claude_agents/two_settings.json"); J={**(json.loads(o.read_text()) if o.is_file() else {}),**J}; o.write_text(json.dumps(J,indent=1))
            for tau in (int(100*STOP),80,90):
                with gzip.open(OUT/f"searches_stop{tau}.csv.gz","wt",newline="") as f:
                    w=csv.writer(f); w.writerow("setting signal sample order iz ix iy answer_iz answer_ix answer_iy outcome images_charged requests refused returned certainty stopped_sure".split())
                    for setting,signal in product(("known","new"),("raw","corrected")):
                        p=OUT/f"{setting}_{signal}.jsonl"
                        for q in map(json.loads,p.open() if p.is_file() else []):
                            r=stop_at(q,tau/100); n=r[7]; w.writerow([setting,signal,q["sample"],q["order"],*q["start"],*q["favourite"][n-1],"right" if r[0] else "wrong",r[1],n,sum(g is None for g in q["got"][:n]),int(r[6]),r[2],int(r[5])])
