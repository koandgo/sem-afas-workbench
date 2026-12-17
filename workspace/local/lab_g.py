import sys; sys.path[:0]=[".","scripts","local"]
import pickle,numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from lab_f import NAMES
out=pickle.load(open('outputs/claude_agents/states_tune.pkl','rb'))
def play(o,rule):
    for r in o['rows']:
        if r[2] and rule(r): return tuple(r[1])==o['c'],r[0]
    return (o['outcome']=='success'),o['steps']
def line(os,rule): x=np.array([play(o,rule) for o in os],float); return f"{100*x[:,0].mean():5.1f}% @ {x[:,1].mean():4.1f}"
for cfg in ('plain','advisor','both','both1'):
    os=[o for o in out if o['cfg']==cfg]; print('==',cfg,'no stop',line(os,lambda r:False))
    print('  unchanged k :',' | '.join(f"{k}: "+line(os,lambda r:r[3]>=k) for k in (3,4,5,6,8,10)))
    ei=NAMES.index('logEI'); zi=NAMES.index('zmax')
    print('  exp. improv.:',' | '.join(f"{t}: "+line(os,lambda r:r[4][ei]<t) for t in (-3,-4,-5,-6,-7,-8)))
    # learned check, leave one sample out
    for name,mk in (('logistic',lambda:make_pipeline(StandardScaler(),LogisticRegression(C=.3,max_iter=2000))),('trees',lambda:HistGradientBoostingClassifier(max_depth=3,max_iter=80,learning_rate=.08,min_samples_leaf=30))):
        P={}; Y=[];Q=[]
        for v in sorted({o['v'] for o in os}):
            tr=[(r[4],tuple(r[1])==o['c']) for o in out if o['v']!=v for r in o['rows'] if r[2]]
            m=mk().fit(np.array([a for a,_ in tr]),np.array([b for _,b in tr]))
            for o in os:
                if o['v']==v:
                    rr=[r for r in o['rows'] if r[2]]
                    if rr:
                        p=m.predict_proba(np.array([r[4] for r in rr]))[:,1]
                        for r,q in zip(rr,p): P[id(r)]=q; Y.append(tuple(r[1])==o['c']); Q.append(q)
        print(f'  {name:8s} AUC {roc_auc_score(Y,Q):.3f}:',' | '.join(f"{t}: "+line(os,lambda r:P[id(r)]>t) for t in (.6,.7,.8,.85,.9,.95)))
