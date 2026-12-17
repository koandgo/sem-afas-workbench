"""Grader prompts on the pairs the formula cannot settle (scores within 10%), tuning half."""
import sys; sys.path[:0]=[".","scripts","local"]
import warnings; warnings.filterwarnings("ignore")
from lab_h import *
from lab_k import pairs
def hard(n=160,seed=0,half='tune'):
    R=[r for r in pairs(half) if abs(r['g']['lmin'])<.1]; rng=np.random.default_rng(seed); by={}
    for r in R: by.setdefault(r['v'],[]).append(r)
    for v in by: rng.shuffle(by[v])
    out=[]; k=0; vs=sorted(by)
    while len(out)<min(n,len(R)):
        v=vs[k%len(vs)]; k+=1
        if by[v]: r=by[v].pop(); out.append({**r,'flip':bool(rng.random()<.5)})
    return out
S1=obj(better={"type":"string","enum":["A","B"]},confidence=num("0.5 to 1"))
BASE="""These are two scanning electron microscope images, A then B, of the same area of one sample. Only the focus and astigmatism settings differ, by a few small steps. Which is closer to perfect focus?

"""
CUE="""Judge fine detail: crisp edges and small features that are resolved in one image and smeared in the other. Directional smearing means astigmatism and counts as worse. Ignore brightness, contrast and noise grain, which do not indicate focus. `confidence` is your probability, from 0.5 to 1, that your choice is right; use 0.5 when you cannot tell."""
WEAK="""The two images have nearly the same overall sharpness, so look for what the overall impression hides. Pick two or three small features such as particle edges, pores or thin lines and compare the same ones in A and B. The better image is the one whose edges are thin in EVERY direction: if one image has some edges that are very crisp but edges at right angles to them are soft or doubled, it is astigmatic and is the worse one. Ignore brightness, contrast and noise grain. `confidence` is your probability, from 0.5 to 1, that your choice is right; use 0.5 when you cannot tell."""
def crop(v,q,k=3):
    """The most detailed square of the reference image, enlarged, cut from the same place in both."""
    a=C.Images(SIM,v,G.center(v)).array(q[0]).astype(float); n=min(a.shape)//2; gy,gx=np.gradient(a); e=(gy**2+gx**2); best=None
    for i in range(0,a.shape[0]-n+1,max(1,n//4)):
        for j in range(0,a.shape[1]-n+1,max(1,n//4)):
            s=e[i:i+n,j:j+n].sum()
            if best is None or s>best[0]: best=(s,i,j)
    _,i,j=best; out=[]
    for p in q:
        im=Image.fromarray(C.Images(SIM,v,G.center(v)).array(p)[i:i+n,j:j+n]).resize((n*k,n*k),Image.BICUBIC); b=io.BytesIO(); im.save(b,"PNG")
        out.append({"type":"image","source":{"type":"base64","media_type":"image/png","data":base64.standard_b64encode(b.getvalue()).decode()},"_size":im.size})
    return out
def gq(fmt,r,flip):
    v=r['v']; q=(r['b'],r['a']) if flip else (r['a'],r['b']); sc=2 if 'x2' in fmt else 1
    c=[T("A:"),img(v,q[0],sc),T("B:"),img(v,q[1],sc)]
    if 'crop' in fmt: z=crop(v,q); c=[T("A:"),img(v,q[0]),T("A, part of it enlarged:"),z[0],T("B:"),img(v,q[1]),T("B, the same part enlarged:"),z[1]]
    return c+[T(BASE+(WEAK if 'cue' in fmt else CUE))],S1
def p_new(a,flip):
    if not a: return .5
    p=min(max(float(a['confidence']),.5),.99); p=p if a['better']=='A' else 1-p
    return 1-p if flip else p
if __name__=="__main__":
    n=int(sys.argv[1]); R=hard(n); B=Batch(25.0); y=np.array([r['y'] for r in R]); v=np.array([r['v'] for r in R])
    print(len(R),'pairs,',len(set(v)),'samples; new better',y.mean().round(2),'| formula right',np.mean((np.array([r['g']['lmin'] for r in R])>0)==y).round(3),'| trained model',np.mean((np.array([r['g']['net'] for r in R])>0)==y).round(3),flush=True)
    F=np.array([[r['g']['lmin']/.1,r['g']['ptot']/.2,r['g']['net']] for r in R])
    def loo(Z):
        o=np.zeros(len(R))
        for g in set(v): o[v==g]=LogisticRegression(C=1).fit(Z[v!=g],y[v!=g]).predict_proba(Z[v==g])[:,1]
        return np.mean((o>.5)==y),roc_auc_score(y,o)
    print('free signals combined: accuracy %.3f AUC %.3f'%loo(F),flush=True)
    for spec in sys.argv[2:]:
        m,e,f=spec.split(':'); live=f.endswith('!'); f=f.rstrip('!')
        if 'swap' in f:
            A=B.ask([(SHORT[m],e,*gq(f,r,k)) for r in R for k in (False,True)],live=live,tag='hard '+spec); p=np.array([(p_new(A[2*i],False)+p_new(A[2*i+1],True))/2 for i in range(len(R))])
        else:
            A=B.ask([(SHORT[m],e,*gq(f,r,r['flip'])) for r in R],live=live,tag='hard '+spec); p=np.array([p_new(a,r['flip']) for a,r in zip(A,R)])
        L=np.log(np.clip(p,.02,.98)/(1-np.clip(p,.02,.98)))
        print(f"{spec:26s} right {np.mean(np.where(p==.5,.5,(p>.5)==y)):.3f} AUC {roc_auc_score(y,p):.3f} | with free signals: right %.3f AUC %.3f"%loo(np.c_[F,L]),flush=True)
