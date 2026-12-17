"""Review questions at the moments the search would actually stop (answer unchanged 3, 4 or 5 times)."""
import sys; sys.path[:0]=[".","scripts","local"]
import lab_h as H
from lab_h import *
def stops(n=200,seed=0,cfgs=('plain','both1'),ks=(3,4,5),half='tune'):
    out=pickle.load(open(f'outputs/claude_agents/states_{half}.pkl','rb')); rng=np.random.default_rng(seed); pool={0:{},1:{}}; seen=set()
    for o in out:
        if o['cfg'] not in cfgs: continue
        for k in ks:
            r=next((r for r in o['rows'] if r[2] and r[3]>=k),None)
            if r is None: continue
            key=(o['v'],tuple(map(tuple,r[5])),tuple(r[1]))
            if key in seen: continue
            seen.add(key); y=int(tuple(r[1])==o['c'])
            pool[y].setdefault(o['v'],[]).append(dict(v=o['v'],a=tuple(r[1]),X=[tuple(q) for q in r[5]],f=r[4],c=o['c'],y=y))
    S=[]
    for y in (0,1):
        want=min(n//2,sum(map(len,pool[y].values()))); vs=sorted(pool[y]); k=0; got=0
        while got<want:
            v=vs[k%len(vs)]; k+=1
            if pool[y][v]: S.append(pool[y][v].pop(int(rng.integers(len(pool[y][v]))))); got+=1
    return S
ASK="`p_best` is your probability, from 0 to 1, that the candidate is exactly the sharpest setting, so that moving any knob by one position would make the image worse."
def lines(v,X,a):
    """Scores along each knob through the candidate: the evidence a person would look at first."""
    s={q:100*score(v,q)/score(v,a) for q in X}; out=[]
    for k,name in enumerate(('focus z','astigmatism x','astigmatism y')):
        on=sorted((q[k]-a[k],s[q]) for q in X if all(q[j]==a[j] for j in range(3) if j!=k))
        lo,hi=any(d==-1 for d,_ in on),any(d==1 for d,_ in on)
        out.append(f"{name}: "+", ".join(f"{d:+d}: {x:.1f}" for d,x in on)+("" if lo and hi else "  (untried: "+" and ".join(n for n,h in (("-1",lo),("+1",hi)) if not h)+")"))
    return "\n".join(out)
def q2(fmt,s):
    v,X,a=s['v'],s['X'],s['a']; S=obj(p_best=num("0 to 1"))
    if fmt=='lines':
        return [T(KNOBS+"Someone is adjusting the knobs and measures sharpness with a formula, which is reliable but not perfect. It is highest at the best setting and falls off smoothly and roughly symmetrically on each knob; a typical one-position error on one knob lowers it by 2 to 15 percent. The candidate is the current favourite (score 100).\n\nScores on the lines through the candidate:\n"+lines(v,X,a)+"\n\nAll settings tried, as offsets from the candidate, worst first:\n"+table(v,X,a)+"\n\nOnly a candidate with lower scores on both sides of every knob is proven; for an untried side, judge from the other settings which way the peak leans. Low scores everywhere with a flat top can also mean the search is stuck far from the true peak. "+ASK)],S
    if fmt=='near+lines':
        c=[T("Candidate:"),img(v,a)]; near=sorted((q for q in X if q!=a),key=lambda q:(sum(abs(i-j) for i,j in zip(q,a)),-score(v,q)))[:3]
        for i,q in enumerate(near): c+=[T(f"Neighbour {i+1}, offset {OFF(q,a)}:"),img(v,q)]
        return c+q2('lines',s)[0]+[T("Use the images as well: a truly focused image has crisp edges in every direction, while a candidate that is still soft or smeared is not the best setting, whatever its score.")],S
    return question(fmt,s)
def within(S,q):
    """AUC inside each sample, weighted by the number of right/wrong pairs."""
    w=t=0
    for v in {s['v'] for s in S}:
        a=[x for s,x in zip(S,q) if s['v']==v and s['y']]; b=[x for s,x in zip(S,q) if s['v']==v and not s['y']]
        t+=sum((x>y)+.5*(x==y) for x in a for y in b); w+=len(a)*len(b)
    return t/max(w,1)
if __name__=="__main__":
    B=Batch(25.0); S=stops(); p=free_p(S)
    import os
    if os.environ.get("HALF"): S,p=S[::2],p[::2]
    print(len(S),'stops',sum(s['y'] for s in S),'right;',len({s['v'] for s in S}),'samples; free check within-sample AUC',round(within(S,p),3),flush=True)
    for spec in sys.argv[1:]:
        m,e,f=spec.split(':'); live=f.endswith('!'); f=f.rstrip('!')
        q=report(S,p,spec,B.ask([(SHORT[m],e,*q2(f,s)) for s in S],live=live,tag='stops '+spec)); print('    within-sample AUC',round(within(S,q),3),flush=True)
