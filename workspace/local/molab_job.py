_s=np.frombuffer(__import__("base64").b64decode(D["st"]),np.uint16).reshape(40,16)
ST={v:[tuple(int(i) for i in np.unravel_index(int(k),SH[v])) for k in _s[j]] for j,v in enumerate(VS)}
RLS,RLN,NUM,PRICE=np.array(D["rls"]),np.array(D["rln"]),np.arange(1,41),.01
OUT=Path(os.environ.get("OUTJ","/marimo/search_results.jsonl")); BATCH=int(os.environ.get("BATCH","160"))
GROUPS={"all":NUM>0,"1-13":NUM<=13,"14-40":NUM>=14,"no 14,16,17":~np.isin(NUM,(14,16,17))}
key=lambda q:json.dumps(q,sort_keys=True)
_c={}
if OUT.is_file():
    for l in OUT.open(): r=json.loads(l); _c[r["cfg"],r["rung"]]=r
def run(q,rung):
    k=(key(q),rung)
    if k not in _c:
        a,b={"A":(0,4),"B":(4,16)}[rung]; S=[(v,s) for v in VS for s in ST[v][a:b]]; R=play(S,q,batch=BATCH)
        r=dict(cfg=k[0],rung=rung,ok=[int(x[0]) for x in R],n=[x[1] for x in R],out=[x[5] for x in R])
        with OUT.open("a") as f: f.write(json.dumps(r)+"\n")
        _c[k]=r
    return _c[k]
def table(q,rungs="AB"): return np.concatenate([np.stack([np.array(r[k],float).reshape(40,-1) for k in ("ok","n","out")],-1) for r in (run(q,x) for x in rungs)],1).mean(1)
net=lambda t:t[:,0]-PRICE*t[:,1]
def ci(d,n=4000): return np.percentile(d[np.random.default_rng(0).integers(40,size=(n,40))].mean(1),[2.5,97.5])
def line(name,t,base=None):
    s=f"{name:26s} "+" | ".join(f"{g} {100*t[m,0].mean():.1f}/{t[m,1].mean():.1f}" for g,m in GROUPS.items())
    if base is not None: e=net(t)-net(base); lo,hi=ci(e); s+=f" | net {100*e.mean():+.1f} ({100*lo:+.0f} to {100*hi:+.0f})"
    return s
def nested(T):
    ks=list(T); N=np.stack([net(T[k]) for k in ks]); out=np.zeros((40,3)); c=[]
    for f in range(5): i=int(N[:,FOLD!=f].mean(1).argmax()); c.append(ks[i]); out[FOLD==f]=T[ks[i]][FOLD==f]
    return out,c,float(np.mean([N[ks.index(k)][FOLD!=f].mean()-N[ks.index(k)][FOLD==f].mean() for f,k in enumerate(c)]))
BASE=dict(real=True,limits=False,risk=2.0,fall=.2,level="train")
def quality():
    with np.load(NBANK/"vol_01.npz") as z: ms=[k for k in z.files if k not in ("tiles","lmin2_var","lmin2_mean")]
    rows=[]
    for m in ms:
        r=[]
        for v in VS:
            f=logs(v,m)[2:-2,2:-2,2:-2]; c=tuple(int(a) for a in G.center(v)); nb=[tuple(np.add(c,e)) for e in np.vstack([np.eye(3,dtype=int),-np.eye(3,dtype=int)])]
            r.append((f[c]>=f.max(),all(f[c]>f[n] for n in nb),int((f>f[c]).sum())+1))
        r=np.array(r,float); rows.append((m,r[:,0].mean(),r[:13,0].mean(),r[13:,0].mean(),r[:,1].mean(),np.median(r[:,2])))
    rows.sort(key=lambda t:-t[1])
    print("measure (brightness divided out): best setting is the top score, all | 1-13 | 14-40 | beats its 6 neighbours",flush=True)
    for m,*r in rows: print(f"{m:11s} {100*r[0]:3.0f}% | {100*r[1]:3.0f}% | {100*r[2]:3.0f}% | {100*r[3]:3.0f}%",flush=True)
    json.dump(rows,open("/marimo/measure_quality_bright.json","w")); return [m for m,*_ in rows]
def rank(names,show=99):
    b=table({**BASE,"measures":["lmin"],"lift":3.}); print(line("lmin lift 3",b),flush=True); T={}
    for m in names:
        for lift in (0.,3.,6.): T[m,lift]=table({**BASE,"measures":m.split(","),"lift":lift})
    best={m:max((0.,3.,6.),key=lambda l:net(T[m,l]).mean()) for m in names}
    for m in sorted(names,key=lambda m:-net(T[m,best[m]]).mean())[:show]: print(line(f"{m} lift {best[m]:.0f}",T[m,best[m]],b),flush=True)
    return T
def tops(T,k):
    """The k best names for each fold, judged on its training samples only."""
    ks=list(T); N=np.stack([net(T[q]) for q in ks]); out=[]
    for f in range(5):
        got=[]
        for i in np.argsort(-N[:,FOLD!=f].mean(1)):
            if ks[i][0] not in got: got.append(ks[i][0])
            if len(got)==k: break
        out+=[g for g in got if g not in out]
    return out
def full(qs,name):
    """Every start. ``qs`` is one configuration, or one for each fold."""
    qs=qs if isinstance(qs,list) else [qs]*5; t={}; right={}; imgs={}; out={}
    for k in {key(q) for q in qs}:
        S=[(v,tuple(int(i) for i in a)) for v in VS if key(qs[G.fold_of(v)])==k for a in np.ndindex(*SH[v])]
        for (v,_),r in zip(S,play(S,json.loads(k),batch=BATCH)): t.setdefault(v,[]).append((r[0],r[1],r[5])); right.setdefault(v,[]).append(str(int(r[0]))); imgs.setdefault(v,[]).append(r[1])
    a=np.array([np.mean(np.array(t[v],float),0) for v in VS]); print(line(name+" FULL",a),sum(map(len,t.values())),"starts",flush=True)
    with open("/marimo/search_full.jsonl","a") as f: f.write(json.dumps(dict(name=name,cfg=qs,table=a.tolist(),right={v:"".join(right[v]) for v in VS},images=imgs))+"\n")
    return a
def tuner(tag,n1,n2,specs,fix):
    from sklearn.ensemble import RandomForestRegressor
    SP=[s.split(",") for s in specs]; PK=["mix"]*6+["ei"]*2+["ucb","spread","info","toptwo","thompson"]; rng=np.random.default_rng(int.from_bytes(tag.encode()[:4],"little")); ch=lambda *a:a[int(rng.integers(len(a)))]
    def draw():
        q=dict(measures=ch(*SP),noise=[ch(.03,.05,.07,.1,.15)],grow=ch(.07,.1,.15,.2,.3),temper=ch(.3,.4,.5,.7,1.),tail=ch(1.5,3.,5.),soft=ch(3.,4.),bias=ch(.5,1.,2.),scales=ch([1.],[.75,1.,1.33],[.6,.85,1.2,1.6]),pick=ch(*PK),stop=ch(.5,.6,.7,.8,.85,.9,.95),sides=ch(None,"axis","axis","all"),top=ch(True,False),gap=ch(0.,0.,.05,.1,.2),fall=ch(0.,.1,.2,.4),lift=ch(0.,0.,3.,6.),risk=ch(2.,.3,.3,.05))
        if q["pick"]=="mix": q["switch"]=ch(.2,.35,.5,.7)
        if q["pick"]=="ucb": q["beta"]=ch(.5,1.,2.)
        return {**{k:v for k,v in q.items() if v is not None},**fix}
    def feat(q): return [float(q["measures"]==s) for s in SP]+[q["noise"][0],q["grow"],q["temper"],q["tail"],q["soft"],q["bias"],len(q["scales"]),max(q["scales"]),q["stop"],q.get("switch",-1),q.get("beta",0),float(q["top"]),q["gap"],q["fall"],q["lift"],q["risk"]]+[float(q["pick"]==p) for p in dict.fromkeys(PK)]+[float(q.get("sides")==s) for s in ("axis","all")]
    first=dict(noise=[.1],grow=.15,temper=.5,tail=3.,soft=4.,bias=1.,scales=[.75,1.,1.33],pick="mix",stop=.8,switch=.5,top=False,gap=0.,fall=.2,lift=3.,risk=2.,**fix)
    C=[{**first,"measures":s,**x} for s in SP for x in ({},{"sides":"axis"})]+[draw() for _ in range(n1)]; Q={key(q):q for q in C}; t0=time.time()
    def rungA(cs):
        o={}
        for i,q in enumerate(cs):
            o[key(q)]=table(q,"A")
            if i%25==24: print(tag,i+1,"of",len(cs),f"{(time.time()-t0)/60:.0f} min",flush=True)
        return o
    def promote(A,top):
        ks=list(A); N=np.stack([net(A[k]) for k in ks]); return {ks[i] for f in range(5) for i in np.argsort(-N[:,FOLD!=f].mean(1))[:top]}
    A=rungA(C); base=table(C[0]); print(line("untuned",base),flush=True); T={k:table(Q[k]) for k in promote(A,6)|{key(C[0]),key(C[1])}}
    o,c,g=nested(T); print(line(f"random ({len(C)})",o,base),"gap",round(100*g,1),flush=True)
    ks=list(A); X=np.array([feat(Q[k]) for k in ks]); Y=np.stack([net(A[k]) for k in ks]); new=[]
    for f in range(5):
        m=RandomForestRegressor(300,min_samples_leaf=2,random_state=f,n_jobs=2).fit(X,Y[:,FOLD!=f].mean(1)); P=[draw() for _ in range(3000)]; tr=np.stack([e.predict(np.array([feat(q) for q in P])) for e in m.estimators_]); new+=[P[i] for i in np.argsort(-(tr.mean(0)+.5*tr.std(0)))[:n2//5]]
    for q in new: Q[key(q)]=q
    A.update(rungA(new)); T.update({k:table(Q[k]) for k in promote(A,6)}); o,c,g=nested(T); print(line(f"+ model ({len(new)})",o,base),"gap",round(100*g,1),flush=True)
    json.dump(dict(chosen=c,table=o.tolist(),base=base.tolist(),gap=g),open(f"/marimo/tuned_{tag}.json","w"))
    for f,k in enumerate(c): print("fold",f,k,flush=True)
    return [Q[k] for k in c]

def everything():
    t0=time.time(); say=lambda m:print(f"=== {m} ({(time.time()-t0)/60:.0f} min)",flush=True)
    ms=quality(); say("searches with one measure"); T=rank(["lmin"]+[m for m in ms if m!="lmin2"])
    a=tops(T,5); say("pairs of "+" ".join(a)); pairs=[f"{x},{y}" for i,x in enumerate(a) for y in a[i+1:]][:28]; P=rank(pairs+[q.replace(",","+") for q in pairs[:10]],20)
    U={**T,**P}; specs=tops(U,4); specs=(["lmin"] if "lmin" not in specs else [])+specs; say("tuning with "+" | ".join(specs))
    Q=tuner("best",300,150,specs,dict(real=True,limits=False,level="train")); say("full benchmark")
    cur={**BASE,"measures":["lmin"],"level":"train","lift":3.}
    full(Q,"strict corrected tuned per fold"); full(cur,"strict corrected lmin stop 80"); full({**cur,"stop":.9},"strict corrected lmin stop 90")
    full([{**q,"skip_day":True} for q in Q],"strict corrected tuned, no same-day maps"); full({**cur,"limits":True},"limits corrected lmin stop 80"); full({**cur,"limits":True,"stop":.9},"limits corrected lmin stop 90")
    raw={**cur,"measures":["raw_lmin2"]}; full(raw,"strict raw lmin stop 80"); full({**raw,"stop":.9},"strict raw lmin stop 90"); full({**raw,"limits":True},"limits raw lmin stop 80"); full({**raw,"limits":True,"stop":.9},"limits raw lmin stop 90")
    say("all done")
if __name__=="__main__": exec(sys.argv[1]) if len(sys.argv)>1 else everything()
