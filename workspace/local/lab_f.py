"""Collect every stopping opportunity on the tuning half with free evidence, then fit and compare stopping checks."""
import sys,time; sys.path[:0]=[".","scripts"]
import numpy as np, pickle, json
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import norm
from baselines import guided_search as G, agent_net
import torch; torch.set_num_threads(1)
E6=np.vstack([np.eye(3,dtype=int),-np.eye(3,dtype=int)])
CFG={'plain':(dict(measure='lmin',noise=.02,ucb=1.0),''),'advisor':(dict(measure='lmin',noise=.1,ucb=2.0),'a'),'both':(dict(measure='lmin',noise=.1,ucb=2.0),'ga'),'both1':(dict(measure='lmin',noise=.02,ucb=1.0),'ga')}
def feats(s,net):
    X,y,a=s['X'],np.asarray(s['y']),s['answer']; sd_y=y.std()+1e-9; yz=(y-y.mean())/sd_y
    look={tuple(int(v) for v in c):i for i,c in enumerate(s['cand'])}; mu,sd=s['mu'],s['sd']; seen={x:i for i,x in enumerate(X)}
    nb=[tuple(int(v) for v in np.add(a,e)) for e in E6]; im=[b for b in nb if b in seen]; un=[b for b in nb if b not in seen and b in look]
    top=mu[look[a]]
    z=[(mu[look[b]]-top)/np.sqrt(sd[look[b]]**2+1e-6) for b in un]
    allun=np.array([i for c,i in look.items() if c not in seen]); g=(mu[allun]-top)/sd[allun]; ei=np.max(sd[allun]*(g*norm.cdf(g)+norm.pdf(g)))
    ya=yz[seen[a]]; d1=[ya-yz[seen[b]] for b in im]; ns=net.at(net.score,a)
    ax=[int(any(tuple(np.add(a,q)) in seen for q in (E6[k],))and any(tuple(np.add(a,q)) in seen for q in (E6[k+3],))) for k in range(3)]
    return [len(X),s['same'],len(im),sum(ax),min(d1) if d1 else 0,float(np.mean(d1)) if d1 else 0,max(z) if z else -5,np.log(ei+1e-9),ns,min([ns-net.at(net.score,b) for b in nb]) ,np.sort(yz)[-1]-np.sort(yz)[-2],y[seen[a]]-y[0],(y[seen[a]]-np.sort(y)[0])]
NAMES=['n','same','nbrs','axes','mingap','meangap','zmax','logEI','net','netgap','top2','vs start','range']
def one(a):
    v,at,k=a; par,mode=CFG[k]; f=G.fold_of(v); g,ad=agent_net.NetGrader(f,v),agent_net.NetAdvisor(f,v); rows=[]; c=tuple(int(q) for q in G.center(v))
    r=G.Run.__new__(G.Run); r.v,r.at,r.cap,r.c=v,tuple(at),50,c; r.ep=G.Episode(G.table(v),at,50); r.trace=[]
    def t(s):
        if len(s['X'])>=6: rows.append((len(s['X']),s['answer'],s['answer'] in set(s['X']),s['same'],feats(s,g) if s['answer'] in set(s['X']) else None,list(s['X']) ))
    r.gen=G.search(r.ep,dict(images=40,**par),np.random.default_rng(1),grade='g' in mode,advise='a' in mode,trace=t); r.question=r.outcome=r.final=None; r.send(None)
    G.finish(r,lambda run,kind,*q: g.compare(*q) if kind=='grade' else ad.belief(q[0]))
    return dict(v=v,at=at,cfg=k,outcome=r.outcome,steps=r.steps,c=c,rows=rows)
if __name__=="__main__":
    half=sys.argv[1] if len(sys.argv)>1 else 'tune'
    S=json.load(open('outputs/claude_agents/sets.json')); t=time.time()
    with ProcessPoolExecutor(4) as pool: out=list(pool.map(one,[(v,tuple(at),m) for m in CFG for v,at in S[half]],chunksize=20))
    pickle.dump(out,open(f'outputs/claude_agents/states_{half}.pkl','wb')); print(round(time.time()-t),'s',len(out))
