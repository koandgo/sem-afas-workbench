"""Two tuners for the search settings: random search, then a random-forest model that proposes settings.
Every choice for a fold uses only the other folds' samples. Usage: tuner.py TAG N_RANDOM N_MODEL measure_spec ..."""
import sys,time; sys.path[:0]=[".","scripts","local"]
from tunelib import *
from sklearn.ensemble import RandomForestRegressor
TAG,N1,N2,SPECS=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),[s.split(',') for s in sys.argv[4:]] or [['lmin']]
PICKS=['mix']*6+['ei']*2+['ucb','spread','info','toptwo','thompson']
def draw(rng):
    ch=lambda *a:a[int(rng.integers(len(a)))]; q=dict(measures=ch(*SPECS),noise=[ch(.03,.05,.07,.1,.15)],grow=ch(.07,.1,.15,.2,.3),temper=ch(.3,.4,.5,.7,1.),tail=ch(1.5,3.,5.),soft=ch(3.,4.),risk=ch(.02,.05,.1),bias=ch(1.,2.),scales=ch([1.],[.75,1.,1.33],[.6,.85,1.2,1.6]),pick=ch(*PICKS),stop=ch(.5,.6,.7,.8,.85,.9,.95),sides=ch(None,'axis','axis','all'),top=ch(True,False))
    if q['pick']=='mix': q['switch']=ch(.2,.35,.5,.7)
    if q['pick']=='ucb': q['beta']=ch(.5,1.,2.)
    return {k:v for k,v in q.items() if v is not None}
DEF={k:v for k,v in dict(measures=['lmin'],noise=[.1],grow=.15,temper=.5,tail=3.,soft=4.,risk=.05,bias=1.,scales=[.75,1.,1.33],pick='mix',stop=.8,switch=.5,top=False).items()}
def feat(q): return [float(i==SPECS.index(q['measures'])) if q['measures'] in SPECS else 0. for i in range(len(SPECS))]+[q['noise'][0],q['grow'],q['temper'],q['tail'],q['soft'],q['risk'],q['bias'],len(q['scales']),max(q['scales']),q['stop'],q.get('switch',-1),q.get('beta',0),float(q['top'])]+[float(q['pick']==p) for p in ('mix','ei','ucb','spread','info','toptwo','thompson')]+[float(q.get('sides')==s) for s in ('axis','all')]
net=lambda t:t[:,0]-PRICE*t[:,1]
rng=np.random.default_rng(int.from_bytes(TAG.encode()[:4],'little')); t0=time.time()
C=[DEF,{**DEF,'sides':'axis'}]+[draw(rng) for _ in range(N1)]
def rungA(cs,label):
    out={}
    for i,q in enumerate(cs):
        out[key(q)]=table([run(q,'A')])
        if i%10==9: print(label,i+1,'of',len(cs),f'{(time.time()-t0)/60:.0f} min',flush=True)
    return out
A=rungA(C,'random'); Q={key(q):q for q in C}
def promote(A,top):
    ks=list(A); n=np.stack([net(A[k]) for k in ks]); return {ks[i] for f in range(5) for i in np.argsort(-n[:,FOLD!=f].mean(1))[:top]}
def full(ks): return {k:table([run(Q[k],'A'),run(Q[k],'B')]) for k in ks}
base=full([key(DEF)])[key(DEF)]; print(line('current settings',base),flush=True)
R=full(promote(A,6)|{key(q) for q in C[:2]}); o,c,gap=nested(R); print(line(f'{TAG}: random search ({len(C)})',o,base),'| train-test gap',round(100*gap,1),flush=True); print('   ',c[:5],flush=True)
if N2:
    ks=list(A); X=np.array([feat(Q[k]) for k in ks]); Y=np.stack([net(A[k]) for k in ks]); new=[]
    for f in range(5):
        m=RandomForestRegressor(300,min_samples_leaf=2,random_state=f,n_jobs=2).fit(X,Y[:,FOLD!=f].mean(1)); P=[draw(rng) for _ in range(3000)]; tr=np.stack([e.predict(np.array([feat(q) for q in P])) for e in m.estimators_]); u=tr.mean(0)+.5*tr.std(0); new+=[P[i] for i in np.argsort(-u)[:N2//5]]
        if f==0: im=sorted(zip(m.feature_importances_,[*(','.join(s) for s in SPECS),'noise','grow','temper','tail','soft','risk','bias','n scales','max scale','stop','switch','beta','top','mix','ei','ucb','spread','info','toptwo','thompson','axis','all']),reverse=True)[:8]; print('matters most:',[(n,round(i,2)) for i,n in im],flush=True)
    for q in new: Q[key(q)]=q
    A2={**A,**rungA(new,'model')}; R2={**R,**full(promote(A2,6))}; o,c,gap=nested(R2); print(line(f'{TAG}: + model-guided ({len(new)})',o,base),'| train-test gap',round(100*gap,1),flush=True)
json.dump(dict(chosen=[json.loads(k) for k in c],table=o.tolist(),base=base.tolist(),gap=gap),open(f'outputs/claude_agents/tuned_{TAG}.json','w'),indent=1)
for f,k in enumerate(c): print('fold',f,k)
