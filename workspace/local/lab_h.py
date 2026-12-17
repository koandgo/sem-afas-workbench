"""Review questions: 'is this setting exactly the best?' at real stopping opportunities of the tuning half."""
import sys; sys.path[:0]=[".","scripts","local"]
import pickle, io, base64, json, warnings, numpy as np; warnings.filterwarnings("ignore")
from functools import lru_cache
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from baselines import guided_search as G, claude_agents as C
from baselines.claude_batch import Batch, SHORT, CapReached
from sem_fastgym import SEMSimulator
SIM=SEMSimulator("data/sem_fastgym_v1")
@lru_cache(maxsize=6000)
def img(v,pos,scale=1):
    im=Image.fromarray(C.Images(SIM,v,G.center(v)).array(pos)); im=im if scale==1 else im.resize((int(im.width*scale),int(im.height*scale)),Image.BICUBIC)
    b=io.BytesIO(); im.save(b,"PNG"); return {"type":"image","source":{"type":"base64","media_type":"image/png","data":base64.standard_b64encode(b.getvalue()).decode()},"_size":im.size}
T=lambda s:{"type":"text","text":s}
num=lambda d:{"type":"number","description":d}; obj=lambda **p:{"type":"object","properties":p,"required":list(p),"additionalProperties":False}
KNOBS="""A scanning electron microscope has three knobs: focus (z), astigmatism x and astigmatism y, each with \
whole-number positions. Exactly one setting gives the sharpest image. Wrong focus blurs in all directions; wrong \
astigmatism smears detail along one direction. """
OFF=lambda q,s:"z{:+d} x{:+d} y{:+d}".format(*(int(a-b) for a,b in zip(q,s)))
def score(v,q): t=G.table(v); m=int(t['margin']); return float(t['measure__lmin'][tuple(int(a)+m for a in q)])
def table(v,X,best):
    s0=score(v,X[0]); return "\n".join(f"{OFF(q,best)}: {100*score(v,q)/score(v,best):.1f}" for q in sorted(X,key=lambda q:score(v,q)))
def question(fmt,s):
    v,X,a=s['v'],s['X'],s['a']; rest=sorted((q for q in X if q!=a),key=lambda q:-score(v,q)); near=[q for q in rest if sum(abs(i-j) for i,j in zip(q,a))<=2]
    ask="`p_best` is your probability, from 0 to 1, that the candidate is exactly the sharpest setting, so that moving any knob by one position would make the image worse."
    S=obj(p_best=num("0 to 1"))
    if fmt=='one': return [img(v,a),T(KNOBS+"Someone is adjusting the knobs and this is the best image so far, the candidate. Judge the finest detail you can see. "+ask)],S
    if fmt in('rivals','rivals+table'):
        c=[T("Candidate:"),img(v,a)]
        for i,q in enumerate(rest[:3]): c+=[T(f"Rival {i+1}, offset from the candidate {OFF(q,a)}:"),img(v,q)]
        t=KNOBS+"Someone is adjusting the knobs. The candidate is their best image so far and the rivals are the next best. "
        if fmt=='rivals+table': t+="Below are all settings tried, as offsets from the candidate, with a sharpness score (candidate = 100, reliable but not perfect), worst first:\n"+table(v,X,a)+"\n\n"
        return c+[T(t+"First check whether any rival is really sharper than the candidate, then whether an untried neighbouring setting could be. "+ask)],S
    if fmt=='table':
        return [T(KNOBS+"Someone is adjusting the knobs and measures sharpness with a formula, reliable but not perfect. The score is highest at the best setting and falls off smoothly and roughly symmetrically around it on each knob. Settings tried so far, as offsets from the current candidate (candidate = 100), worst first:\n"+table(v,X,a)+"\n\nConsider for each knob whether both sides of the candidate have been tried, or whether the scores suggest the peak lies to one side. "+ask)],S
def states(n=200,seed=0,cfg='both',half='tune'):
    out=pickle.load(open(f'outputs/claude_agents/states_{half}.pkl','rb')); rng=np.random.default_rng(seed); pool={0:{},1:{}}
    for o in out:
        if o['cfg']!=cfg: continue
        for r in o['rows']:
            if r[2] and r[3]>=2 and 8<=r[0]<=24: pool[int(tuple(r[1])==o['c'])].setdefault(o['v'],[]).append(dict(v=o['v'],a=tuple(r[1]),X=[tuple(q) for q in r[5]],f=r[4],c=o['c'],y=int(tuple(r[1])==o['c'])))
    S=[]
    for y in (0,1):
        vs=sorted(pool[y]); k=0
        while sum(s['y']==y for s in S)<n//2:
            v=vs[k%len(vs)]; k+=1
            if pool[y][v]: S.append(pool[y][v].pop(int(rng.integers(len(pool[y][v])))))
            if not any(pool[y].values()): break
    return S
def free_p(S,cfg='both'):
    out=pickle.load(open('outputs/claude_agents/states_tune.pkl','rb')); p=np.zeros(len(S))
    for v in {s['v'] for s in S}:
        tr=[(r[4],tuple(r[1])==o['c']) for o in out if o['v']!=v for r in o['rows'] if r[2]]
        m=make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=2000)).fit(np.array([a for a,_ in tr]),np.array([b for _,b in tr]))
        for i,s in enumerate(S):
            if s['v']==v: p[i]=m.predict_proba(np.array([s['f']]))[0,1]
    return p
def combine(S,p,q):
    """AUC after adding Claude's answer to the free check, fitted with each sample left out."""
    L=lambda a:np.log(np.clip(a,.02,.98)/(1-np.clip(a,.02,.98))); y=np.array([s['y'] for s in S]); v=np.array([s['v'] for s in S]); Z=np.c_[L(p),L(q)]; o=np.zeros(len(S))
    for g in set(v): m=LogisticRegression(C=1).fit(Z[v!=g],y[v!=g]); o[v==g]=m.predict_proba(Z[v==g])[:,1]
    return roc_auc_score(y,o)
def report(S,p,name,A):
    q=np.array([a['p_best'] if a else .5 for a in A],float); q=np.clip(np.where(q>1,q/100,q),0,1); y=[s['y'] for s in S]
    print(f"{name:32s} Claude alone AUC {roc_auc_score(y,q):.3f} | free check {roc_auc_score(y,p):.3f} | together {combine(S,p,q):.3f}",flush=True); return q
if __name__=="__main__":
    B=Batch(25.0); S=states(200); p=free_p(S); print(len(S),'states',len({s['v'] for s in S}),'samples')
    for spec in sys.argv[1:]:
        m,e,f=spec.split(':'); live=f.endswith('!'); f=f.rstrip('!')
        report(S,p,spec,B.ask([(SHORT[m],e,*question(f,s)) for s in S],live=live,tag=spec))
