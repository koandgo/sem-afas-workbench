"""Sonnet as the checker of the search under the new rules, half-price batches, hard spending cap.

Same role, model and thresholds as the earlier Sonnet check (medium effort, pictures, asked from 40%, stop at 75%), but
  known  Sonnet is told typical score drops, rounded, that hold on samples recorded on other days
  new    Sonnet is told only general facts, no numbers from any sample
and in both: no name, date, grid size, start marking or guess about distance; recorded images only.
Each search follows its own saved run without Sonnet up to the first question, so the two can be compared start by start.

  sonnet_fair.py rehearse known raw 1 vol_01,vol_20     play with a stand-in, nothing is sent
  sonnet_fair.py send known,new raw,corrected 30 CAP    the paid run (CAP = most it may spend, in dollars)
"""
import sys,os,json,time; sys.path[:0]=[".","scripts","local"]
from functools import lru_cache
from pathlib import Path
import numpy as np, torch
import two_settings as TS
from baselines import claude_search as CS, claude_batch as CB
OUT=Path("outputs/sonnet_fair"); ASK,SURE,LAST,PART=.4,.75,TS.IMAGES,400; KNOBS=("focus z","astigmatism x","astigmatism y")

# ---------------------------------------------------------------- what Sonnet is told
BASE="""A scanning electron microscope has three knobs: focus (z), astigmatism x and astigmatism y, each with whole-number positions. \
Exactly one setting of all three gives the clearest image, and the job is to find exactly that one with few images. Each image gets a \
sharpness score from a formula."""
SAME="""- Errors on several knobs multiply.
- Comparing the two sides of a knob shows which way the peak leans: equal scores on both sides mean the knob is centred.
- Far from the peak the score is low and nearly flat, so small differences there mean little.
- Sometimes astigmatism and focus errors partly cancel, which makes a diagonal ridge or a false peak away from the best setting."""
GENERAL=f"""What is known in general (nothing has been measured on samples like this one):
- The score normally has one main peak at the best setting and falls off on both sides of every knob. How fast it falls off differs \
between samples and knobs, so judge it from the scores below.
{SAME}"""
# Wording and rounded numbers chosen by the user. Medians over other-day samples (measured()) range 58-71, 31-37, 17-23 for focus and 73-83, 42-55, 25-35 for astigmatism.
KNOWN=f"""What is known from other samples:
- The score typically has a peak at the best setting. One position off in focus typically leaves about 60% of the peak score, two 30%, \
three 19%. One position off on an astigmatism knob leaves 80%, two 50%, three 30%.
{SAME}"""
def measured(train,signal):
    """Median % of the peak score left 1, 2 and 3 positions off, in focus and on the astigmatism knobs, on the given samples only."""
    drop={}
    for u in train:
        f,c=TS.score(u,signal),TS.best(u); g=np.exp(f-f[c])
        for k in range(3):
            for d in (1,2,3):
                r=[g[tuple(c[j]+(s*d if j==k else 0) for j in range(3))] for s in (1,-1) if 0<=c[k]+s*d<f.shape[k]]
                if r: drop.setdefault((k>0,d),[]).append(np.mean(r))
    return [round(100*float(np.median(drop[a,d]))) for a in (0,1) for d in (1,2,3)]
REVIEW="""{facts}

A search program proposes an answer. Offsets are from its favourite, A (score 100). Settings tried, worst first:
{table}

Lines through the favourite:
{lines}

Candidates for the best setting, with the program's probabilities, which compare the scores with {source}:
{names}

The program can miss a lean toward an untried neighbour or be caught on a false peak. How far the best setting is from the settings \
tried is not known. Give your own probability that each candidate is exactly the best setting, and `other` for anything else, adding up \
to 1. In `check`, name the one untried setting (offset from A) that would best settle the remaining doubt."""
def question(q,train):
    """q: one search waiting for an answer. Only offsets, scores and pictures of the candidates go in."""
    s=q["state"]; v,a=q["sample"],s["favourite"]; got={tuple(x):g for x,g in zip(q["asked"],q["got"]) if g is not None}; gone={tuple(x) for x,g in zip(q["asked"],q["got"]) if g is None}
    rel=lambda x:100*np.exp(got[x]-got[a]); off=lambda x:CS.OFF(x,a); lines=[]
    for k,name in enumerate(KNOBS):
        on=sorted((x[k]-a[k],rel(x)) for x in got if all(x[j]==a[j] for j in range(3) if j!=k)); side=lambda d:tuple(a[j]+(d if j==k else 0) for j in range(3))
        lack=[f"{d:+d}" for d in (-1,1) if side(d) not in got and side(d) not in gone]; no=[f"{d:+d}" for d in (-1,1) if side(d) in gone]
        lines.append(f"{name}: "+", ".join(f"{d:+d}: {y:.0f}" for d,y in on)+(f"  (untried: {' and '.join(lack)})" if lack else "")+(f"  (can't be imaged: {' and '.join(no)})" if no else ""))
    names="\n".join(f"{n}: offset {off(o)}, "+(f"score {rel(o):.0f}" if o in got else "untried")+f", program says {p:.2f}" for n,o,p in zip("ABCD",s["options"],s["chances"]))
    c=[]
    for n,o in zip("ABCD",s["options"]):
        if o in got: c+=[CS.T(f"Candidate {n}:"),CS._image(v,o)]
    table="\n".join(f"{off(x)}: {rel(x):.0f}" for x in sorted(got,key=got.get))
    text=REVIEW.format(facts=BASE+"\n\n"+(KNOWN if q["setting"]=="known" else GENERAL),table=table,lines="\n".join(lines),names=names,
                       source="those of other samples" if q["setting"]=="known" else "many general one-peak shapes")
    return c+[CS.T(text)],CS.obj(A=CS.NUM,B=CS.NUM,C=CS.NUM,D=CS.NUM,other=CS.NUM,check=CS.SETTING)

# ---------------------------------------------------------------- the search, stopped at each question
@torch.no_grad()
def advance(M,part,seed=0):
    """Take each search in ``part`` to its next question or its end. The settings already asked for are replayed."""
    lib,sdl=M["lib"],M["sd"]; D,N,R,H=TS.DEV,TS.N,TS.R,TS.H; T,B=len(lib),len(part); rows=torch.arange(B,device=D); gen=torch.Generator(device=D).manual_seed(seed)
    start=np.array([q["start"] for q in part]); F=[TS.score(q["sample"],q["signal"]) for q in part]; iv=M["level_sd"]**-2; tight=lambda a:torch.round(a*1e5)/1e5
    jit=torch.tensor(np.random.default_rng(seed).random(H)*4e-6,dtype=torch.float32,device=D); s=torch.zeros(3,B,T*H,device=D); lg=torch.zeros(B,T*H,device=D); t_i=c_i=None
    seen,closed=(torch.zeros(B,H,dtype=torch.bool,device=D) for _ in range(2)); gone=torch.full((B,H),99.,device=D); first=[None]*B; live=[True]*B; x=torch.zeros(B,3,dtype=torch.long,device=D)
    plan=[[tuple(a) for a in q.pop("plan",None) or q["asked"]] for q in part]
    for q in part: q["asked"],q["got"],q["state"]=[],[],None
    for n in range(1,LAST+1):
        xs=x.tolist(); y=[]
        for i,q in enumerate(part):
            at=tuple(int(a) for a in start[i]+xs[i]); g=float(F[i][at]) if all(0<=a<h for a,h in zip(at,F[i].shape)) else None
            if live[i]: q["asked"].append(at); q["got"].append(g)
            if first[i] is None: first[i]=g if M["level"] is None else M["level"]
            y.append(None if g is None or not live[i] else g-first[i])
        ok=torch.tensor([g is not None for g in y],device=D); on=torch.tensor(live,device=D); yt=torch.tensor([g or 0. for g in y],dtype=torch.float32,device=D); here=TS.cell(x); seen[rows,here]|=ok; closed[rows,here]|=~ok&on
        gone=torch.where(ok[:,None],torch.minimum(gone,(TS.FLAT[None]-x[:,None]).abs().amax(2).float()),gone); d=TS.off(x[:,None]-TS.FLAT[None])
        if t_i is None: m,sd=(a[:,d.reshape(-1)].reshape(T,B,H).permute(1,0,2).reshape(B,-1).float() for a in (lib,sdl))
        else: at=d.gather(1,c_i); m,sd=lib[t_i,at].float(),sdl[t_i,at].float()
        f=ok[:,None].float(); p=f/(sd*sd); r=yt[:,None]-m; s[0]+=p; s[1]+=p*r; s[2]+=p*r*r; lg-=f*torch.log(sd); del m,sd,p,r
        free=s[0]+iv; logp=TS.TEMPER*(lg-.5*torch.log(free)-.5*(s[2]-s[1]**2/free)); del free
        logp.masked_fill_(closed.repeat(1,T) if t_i is None else closed.gather(1,c_i),-torch.inf); w=torch.exp(logp-logp.max(1,keepdim=True).values); del logp
        k=TS.KEEP.get(n)
        if k and k<w.shape[1]:
            i=torch.stack([torch.topk(a,k,sorted=False).indices for a in w]); t_i,c_i=(i//H,i%H) if t_i is None else (t_i.gather(1,i),c_i.gather(1,i)); w,lg=w.gather(1,i),lg.gather(1,i); s=torch.stack([a.gather(1,i) for a in s])
        w/=w.sum(1,keepdim=True); pc=w.reshape(B,T,H).sum(1) if t_i is None else torch.zeros(B,H,device=D).scatter_add_(1,c_i,w)
        top=torch.topk(tight(pc)+jit,4,dim=1).indices; P,im=pc.gather(1,top).tolist(),seen[rows,top[:,0]].tolist(); nxt=[None]*B
        for i,q in enumerate(part):
            if not live[i]: continue
            opt=[tuple(int(a) for a in start[i]+TS.WHERE[o]) for o in top[i].tolist()]; q["favourite"],q["certainty"]=opt[0],round(P[i][0],4); rep=q["reviews"]
            if n==LAST: q["end"],live[i]="out of images",False; continue
            old=next((z for z in rep if z["n"]==n),None)
            if old is None and n>=len(plan[i]) and P[i][0]>=ASK and im[i] and n>=5 and (not rep or rep[-1]["favourite"]!=opt[0] or n>=rep[-1]["n"]+2):
                q["state"]=dict(n=n,favourite=opt[0],options=opt,chances=[round(a,4) for a in P[i]]); live[i]=False; continue
            if old and old["stop"]: q["end"],live[i]="checked and sure",False; continue
            if n<len(plan[i]): nxt[i]=plan[i][n]
            elif old and old["check"] and old["check"] not in q["asked"] and max(abs(a-b) for a,b in zip(old["check"],start[i]))<=R: nxt[i]=old["check"]
        if not any(live): break
        x=torch.zeros(B,3,dtype=torch.long,device=D)
        if any(l and a is None for l,a in zip(live,nxt)):  # the search's own choice, as in two_settings.batch
            shut=seen|closed; ans=top[:,0]; tops=torch.topk(tight(pc)+jit,12,dim=1).indices; hub=TS.FLAT[ans]
            cand=torch.cat([(TS.FLAT[tops][:,:,None]+TS.NEAR).reshape(B,-1,3),hub[:,None]+TS.RING,TS.RING[None].expand(B,-1,-1)],1); inside=(cand.abs()<=R).all(2); cx=TS.cell(cand.clamp(-R,R)); good=inside&~shut.gather(1,cx)
            i=torch.stack([torch.multinomial(a,3000,replacement=True,generator=gen) for a in w]); th,ch=(i//H,i%H) if t_i is None else (t_i.gather(1,i),c_i.gather(1,i)); fr=s[0].gather(1,i)+iv; sh=s[1].gather(1,i)/fr
            K=cx.shape[1]; dx=TS.off(TS.FLAT[cx][:,:,None]-TS.FLAT[ch][:,None]); tt=th[:,None].expand(-1,K,-1); raw=lib[tt,dx].float(); mu=raw+sh[:,None]; va=sdl[tt,dx].float()**2+(1/fr)[:,None]
            wide=torch.exp(-(pc*torch.log(pc.clamp_min(1e-12))).sum(1))>200; gi=torch.where(wide[:,None],TS.BLOCK[ch],ch)[:,None].expand(-1,K,-1)
            wm=torch.zeros(B,K,H,device=D).scatter_add_(2,gi,mu/3000); wc=torch.zeros(B,H,device=D).scatter_add_(1,gi[:,0],torch.full_like(mu[:,0],1/3000))[:,None]
            mean,m2=mu.mean(2),(va+mu*mu).mean(2); between=(wm**2/wc.clamp_min(1e-12)).sum(2); value=(between-mean**2).clamp_min(0)/(m2-between).clamp_min(1e-9)*TS.NEARER**(gone.gather(1,cx)-1); del wm
            choice=cx[rows,torch.where(good,tight(value)+jit[cx],-1e9).argmax(1)]; fav=torch.where(shut,-1.,tight(pc)+jit).argmax(1); pf=pc[rows,ans]
            x=TS.FLAT[torch.where(((pf>=TS.SWITCH)&~seen[rows,ans])|~good.any(1),fav,choice)]
        for i,a in enumerate(nxt):
            if a is not None: x[i]=torch.tensor([int(b)-int(c) for b,c in zip(a,start[i])],device=D)
    return part

# ---------------------------------------------------------------- answers
def settle(q,a):
    """Combine Sonnet's view with the search's, half each, as before. ``a`` is None when there was no usable answer."""
    s=q["state"]; p=s["chances"]; check=None
    if a is None: b=p[0]
    else: b=float(CS.combine(dict(pr=np.array(p)),a)[0]); check=tuple(int(o+a["check"][k]) for o,k in zip(s["favourite"],"zxy"))
    q["reviews"].append(dict(n=s["n"],favourite=s["favourite"],options=s["options"],chances=p,answer=a,combined=round(b,4),check=check,stop=bool(b>=SURE))); q["state"]=None
def result(q):
    back=q["asked"][-1]!=q["favourite"]; return dict(right=q["favourite"]==q["best"],images=len(q["asked"])+back,refused=sum(g is None for g in q["got"]),returned=back)
def searches(setting,signal,last,samples=TS.VS):
    """Fresh searches, each following its saved run without Sonnet up to where the first question would come."""
    S=TS.fixed(1,last); old={(r["sample"],r["order"]):r for r in map(json.loads,(TS.OUT/f"{setting}_{signal}.jsonl").open())}; out=[]
    for v in samples:
        for o,at in S[v]:
            r=old[v,o]; n=next((i for i,(c,z) in enumerate(zip(r["certainty"],r["imaged"]),1) if i>=5 and c>=ASK and z),LAST)
            out.append(dict(setting=setting,signal=signal,sample=v,order=o,start=at,best=TS.best(v),plan=r["asked"][:n],asked=[],got=[],reviews=[],state=None,end=None))
    return out
def group(v,setting): return next(f["fold"] for f in TS.bench.active().plan()["folds"] if v in f["val"])*10+TS.DAY[v] if setting=="known" else 0
def training(v): return tuple(u for u in next(f for f in TS.bench.active().plan()["folds"] if v in f["val"])["train"] if TS.DAY[u]!=TS.DAY[v])
def step(todo,log=print,size=4,saved=lambda:None):
    g={}
    for q in todo: g.setdefault((q["setting"],q["signal"],group(q["sample"],q["setting"])),[]).append(q)
    for (setting,signal,k),qs in g.items():
        t=time.time(); M=TS.known(qs[0]["sample"],signal) if setting=="known" else TS.new()
        for q in qs: assert setting=="new" or all(TS.DAY[u]!=TS.DAY[q["sample"]] for u in M["info"]["train"])
        for a in ("lib","sd"): M[a]=torch.tensor(np.array(M[a],np.float16)).to(TS.DEV)
        for i in range(0,len(qs),size): advance(M,qs[i:i+size],seed=qs[i]["order"])
        log(f"  {setting} {signal} group {k}: {len(qs)} searches, {time.time()-t:.0f} s",flush=True); saved(); del M
        if TS.DEV=="cuda": torch.cuda.empty_cache()

class Safe(CB.Batch):
    """Batches of at most PART questions; after an interruption, answers already paid for are collected, not bought again."""
    def _batch(self,todo,tag):
        f=CB.STORE/"pending.jsonl"; by={p.stem:(p,q) for p,q in todo.items()}; ids=list(by); t=time.time(); wait=[]
        for l in f.open() if f.is_file() else []:
            r=json.loads(l)
            if not r["done"] and set(r["ids"])&set(ids): wait.append(r); ids=[i for i in ids if i not in set(r["ids"])]
        for k in range(0,len(ids),PART):
            part=ids[k:k+PART]; b=self.client.messages.batches.create(requests=[dict(custom_id=i,params=self._params(by[i][1])) for i in part]); r=dict(batch=b.id,ids=part,tag=tag,done=False); wait.append(r)
            with f.open("a") as h: h.write(json.dumps(r)+"\n")
        while wait:
            time.sleep(15)
            for r in list(wait):
                if self.client.messages.batches.retrieve(r["batch"]).processing_status!="ended": continue
                rows=[]
                for z in self.client.messages.batches.results(r["batch"]):
                    if z.custom_id not in by: continue
                    if z.result.type=="succeeded": rows.append(self._save(*by[z.custom_id],z.result.message,.5))
                    else: self.log(f"[{tag}] {z.result.type}")
                self._book(rows,tag,time.time()-t,"batch"); wait.remove(r); L=[json.loads(l) for l in f.open()]
                for a in L: a["done"]=a["done"] or a["batch"]==r["batch"]
                f.write_text("".join(json.dumps(a)+"\n" for a in L))
def save(Q,name): p=OUT/f"{name}.json"; t=p.with_suffix(".part"); t.write_text(json.dumps(Q,default=lambda o:o.item() if hasattr(o,"item") else list(o))); os.replace(t,p)
def load(name,Q=()):
    """Continue a saved run; searches in Q that it doesn't hold yet are added."""
    tup=lambda o:tuple(tup(a) for a in o) if isinstance(o,list) else o; old=json.loads((OUT/f"{name}.json").read_text()); key=lambda q:(q["setting"],q["signal"],q["sample"],q["order"])
    for q in old:
        for k in ("start","best","favourite"): q[k]=tup(q.get(k))
        for k in ("asked","plan"):
            if k in q: q[k]=[tuple(a) for a in q[k]]
        for z in [*q["reviews"],*([q["state"]] if q["state"] else [])]: z["favourite"],z["options"]=tup(z["favourite"]),[tup(a) for a in z["options"]]; z["check"]=tup(z.get("check"))
    have={key(q) for q in old}; return old+[q for q in Q if key(q) not in have]
def play(Q,answer,name,rounds=20):
    for k in range(rounds):
        todo=[q for q in Q if not q["end"] and not q["state"]]; step(todo,saved=lambda:save(Q,name)); save(Q,name); ask=[q for q in Q if q["state"]]
        if not ask: break
        print(f"round {k+1}: {len(ask)} questions",flush=True)
        for q,a in zip(ask,answer(ask,k+1)): settle(q,a)
        save(Q,name)
    return Q
def report(Q):
    for key in sorted({(q["setting"],q["signal"]) for q in Q}):
        g={}
        for q in Q:
            if (q["setting"],q["signal"])==key: g.setdefault(q["sample"],[]).append([*result(q).values(),len(q["reviews"]),q["end"]=="checked and sure"])
        m=np.array([np.mean(np.array(v,float),0) for v in g.values()]).mean(0); print(*key,f"{sum(map(len,g.values()))} searches: {100*m[0]:.1f}% in {m[1]:.1f} images, {m[4]:.2f} questions each, stopped sure {100*m[5]:.0f}%",flush=True)
if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True); mode=sys.argv[1]
    if mode=="rehearse":
        setting,signal,last=sys.argv[2],sys.argv[3],int(sys.argv[4]); Q=searches(setting,signal,last,sys.argv[5].split(",") if len(sys.argv)>5 else TS.VS); rng=np.random.default_rng(0); shown=[]
        def stand_in(ask,k):
            out=[]
            for q in ask:
                c,_=question(q,training(q["sample"])); shown.append(dict(n=q["state"]["n"],size=CB._in_tokens(c),chars=len(c[-1]["text"]),pictures=sum(b["type"]=="image" for b in c)))
                if len(shown)<3 or k==3: (OUT/f"example_{setting}_{signal}_{len(shown)}.txt").write_text("\n".join(b["text"] if b["type"]=="text" else "[picture]" for b in c),encoding="utf-8")
                p=np.array([*q["state"]["chances"],max(1-sum(q["state"]["chances"]),.01)])*rng.uniform(.5,1.5,5); p/=p.sum(); d=[0,0,0]; d[rng.integers(3)]=int(rng.choice((-1,1))); out.append(dict(zip(("A","B","C","D","other"),map(float,p)),check=dict(zip("zxy",d))))
            return out
        t=time.time(); play(Q,stand_in,f"rehearsal_{setting}_{signal}"); report(Q); print(f"{time.time()-t:.0f} s; question size",{k:round(float(np.mean([s[k] for s in shown])),1) for k in shown[0]} if shown else None)
    elif mode=="send":
        settings,signals,last,cap=sys.argv[2].split(","),sys.argv[3].split(","),int(sys.argv[4]),float(sys.argv[5]); f=OUT/"start_spend.json"; B=Safe(1e9)
        if not f.is_file(): f.write_text(json.dumps(B.spent))
        base=json.loads(f.read_text()); B.cap=base+cap; print(f"spent before ${base:.2f}; this run may spend ${cap:.2f}",flush=True)
        for setting in settings:
            Q=[]
            for signal in signals: Q+=searches(setting,signal,last)
            if (OUT/f"{setting}.json").is_file(): Q=load(setting,Q)
            play(Q,lambda ask,k:B.ask([(CB.SHORT["sonnet"],"medium",*question(q,training(q["sample"]))) for q in ask],tag=f"fair {setting} round {k}"),setting); report(Q)
        print(f"finished, new spending ${B.spent-base:.2f}",flush=True)
