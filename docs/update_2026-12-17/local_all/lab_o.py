"""Can Claude improve on the learned-prior search's own belief at the moment it wants to stop?"""
import sys; sys.path[:0]=[".","scripts","local"]
import warnings; warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
from lab_h import *
from lab_j import lines, within
from baselines import landscape_bo as L
P=dict(json.load(open('outputs/claude_agents/final.json'))) if __import__('os').path.exists('outputs/claude_agents/final.json') else {}
def collect(a):
    v,at,levels,par=a; par={k:tuple(x) if isinstance(x,list) else x for k,x in par.items()}; got=[]; left=list(levels)
    c=tuple(int(k) for k in G.center(v)); r=L.Run.__new__(L.Run); r.v,r.at,r.cap,r.c=v,at,50,c; r.ep,r.trace=G.Episode(G.table(v),at,50),[]
    def t(s):
        if left and s['p']>=left[0] and s['answer'] in set(s['X']) and len(s['X'])>=5:
            while left and s['p']>=left[0]: left.pop(0)
            top=[tuple(int(x) for x in s['start']+q) for q in s['cand'][:8]]
            got.append(dict(v=v,at=at,a=s['answer'],X=list(s['X']),c=c,y=int(s['answer']==c),p=s['p'],top=top,ptop=[float(x) for x in s['pr'][:8]]))
    r.gen=L.search(r.ep,{**par,'stop':1.1,'images':30},np.random.default_rng(1),v,trace=t); r.question=r.outcome=r.final=None; r.send(None); return got
def states(half='tune',levels=(.35,.5,.65,.8),workers=6):
    S=json.load(open('outputs/claude_agents/sets.json'))[half]; S=sorted(S,key=lambda s:G.fold_of(s[0]))
    with ProcessPoolExecutor(workers) as pool: out=[x for g in pool.map(collect,[(v,tuple(at),levels,P) for v,at in S],chunksize=12) for x in g]
    pickle.dump(out,open(f'outputs/claude_agents/belief_states_{half}.pkl','wb')); return out
def pick(n,seed=0):
    out=pickle.load(open('outputs/claude_agents/belief_states_tune.pkl','rb')); rng=np.random.default_rng(seed); pool={0:{},1:{}}; seen=set(); S=[]
    for s in out:
        k=(s['v'],tuple(s['X']),s['a'])
        if k not in seen: seen.add(k); pool[s['y']].setdefault(s['v'],[]).append(s)
    for y in (0,1):
        want=min(n//2,sum(map(len,pool[y].values()))); vs=sorted(pool[y]); k=got=0
        while got<want:
            v=vs[k%len(vs)]; k+=1
            if pool[y][v]: S.append(pool[y][v].pop(int(rng.integers(len(pool[y][v]))))); got+=1
    return S
def choice(fmt,s):
    v,X,a=s['v'],s['X'],s['a']; opts=s['top'][:4]; L4='ABCD'
    names="\n".join(f"{L4[i]}: offset {OFF(o,a)}"+(", imaged, score %.1f"%(100*score(v,o)/score(v,a)) if o in X else ", not imaged yet")+(f", model probability {s['ptop'][i]:.2f}" if 'p' in fmt.split('-') else "") for i,o in enumerate(opts))
    t=KNOBS+"Someone is adjusting the knobs and measures sharpness with a formula, reliable but not perfect: it misses small differences within about 5 percent. It is highest at the best setting and falls off on both sides of every knob, usually by 5 to 25 percent for the first step and faster after that; the two sides can differ. Offsets are from the current favourite (score 100).\n\nScores along each knob through the favourite:\n"+lines(v,X,a)+"\n\nAll settings tried, worst first:\n"+table(v,X,a)+"\n\nCandidates for the exact best setting:\n"+names
    if 'p' in fmt.split('-'): t+="\nThe model probabilities compare the scores with how sharpness fell off on 32 other samples. They are a good starting point; change them only where the evidence gives a reason."
    t+="\n\nGive the probability that each candidate is exactly the best setting, and `other` for any setting not listed. They should add up to 1."
    c=[]
    if 'img' in fmt.split('-'):
        for i,o in enumerate(opts):
            if o in X: c+=[T(f"Candidate {L4[i]}:"),img(v,o)]
        t+=" The images show the candidates taken so far; the best one has crisp edges in every direction."
    return c+[T(t)],obj(**{k:num("0 to 1") for k in L4[:len(opts)]},other=num("0 to 1"))
def judge(S,name,A):
    y=np.array([s['y'] for s in S]); pf=np.array([s['p'] for s in S]); v=np.array([s['v'] for s in S]); q=[]; hitC=hitF=hitB=0; lf=lc=lb=0
    for s,a in zip(S,A):
        F=np.array(s['ptop'][:4]+[max(1-sum(s['ptop'][:4]),1e-3)]); opts=s['top'][:4]
        Z=np.array([float(a.get(k,0)) for k in 'ABCD'[:len(opts)]]+[float(a['other'])]) if a else F; Z=np.clip(Z,.005,None); Z/=Z.sum()
        b=np.sqrt(F*Z); b/=b.sum(); t=opts.index(s['c']) if s['c'] in opts else 4; q.append((Z[0],b[0]))
        hitF+=t==0; hitC+=t==int(np.argmax(Z[:4])); hitB+=t==int(np.argmax(b[:4])); lf-=np.log(F[t]+1e-3); lc-=np.log(Z[t]); lb-=np.log(b[t])
    q=np.array(q); n=len(S)
    print(f"{name:26s} stop check AUC: model {roc_auc_score(y,pf):.3f} Claude {roc_auc_score(y,q[:,0]):.3f} both {roc_auc_score(y,q[:,1]):.3f} | within sample {within(S,pf):.3f} {within(S,q[:,0]):.3f} {within(S,q[:,1]):.3f} | picks best: {hitF/n:.2f} {hitC/n:.2f} {hitB/n:.2f} | log loss {lf/n:.3f} {lc/n:.3f} {lb/n:.3f}",flush=True)
if __name__=="__main__":
    if sys.argv[1]=='collect':
        o=states(); print(len(o),'states,',np.mean([s['y'] for s in o]).round(3),'right'); sys.exit()
    n=int(sys.argv[1]); S=pick(n); B=Batch(25.0); print(len(S),'states',sum(s['y'] for s in S),'right; best in top 4:',np.mean([s['c'] in s['top'][:4] for s in S]).round(2),flush=True)
    for spec in sys.argv[2:]:
        m,e,f=spec.split(':'); live=f.endswith('!'); f=f.rstrip('!'); judge(S,spec,B.ask([(SHORT[m],e,*choice(f,s)) for s in S],live=live,tag='belief '+spec))
