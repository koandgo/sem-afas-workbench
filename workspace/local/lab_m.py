import sys,time,os; sys.path[:0]=[".","scripts","local"]
import numpy as np, json, pickle
from concurrent.futures import ProcessPoolExecutor
from baselines import guided_search as G, landscape_bo as L
def one(a):
    v,at,name,par=a; r=L.Run(v,at,50,{**par,'stop':1.1})
    return v,at,name,r.outcome,r.steps,r.c,r.trace
def play(o,tau,ok=lambda x:True):
    for n,q,im,p in o[6]:
        if im and p>=tau: return q==o[5],n
    return o[3]=='success',o[4]
def table(out,names,taus=(.5,.6,.7,.8,.9,.95,.98)):
    for m in names:
        rs=[o for o in out if o[2]==m]; x=lambda t:np.array([play(o,t) for o in rs],float).mean(0)
        at=lambda o,n:any(y[0]==n and y[1]==o[5] for y in o[6])
        print(f'{m:30s}',' '.join(f"{100*np.mean([at(o,n) for o in rs]):5.1f}" for n in (8,12,16,20,24)),'| stop at P: ',' '.join(f"{t}:{100*x(t)[0]:.1f}@{x(t)[1]:.1f}" for t in taus),'| left',round(100*np.mean([o[3]=='left_area' for o in rs]),1),flush=True)
def run(C,half='tune',every=1,workers=8,images=30):
    S=json.load(open('outputs/claude_agents/sets.json'))[half][::every]; S=sorted(S,key=lambda s:G.fold_of(s[0]))
    with ProcessPoolExecutor(workers) as pool: return list(pool.map(one,[(v,tuple(at),m,{'images':images,**C[m]}) for m in C for v,at in S],chunksize=10))
if __name__=="__main__":
    # lab_m.py NAME "{'label': dict(...)}" [every] [half] [workers]
    t=time.time(); which,C=sys.argv[1],eval(sys.argv[2]); every=int(sys.argv[3]) if len(sys.argv)>3 else 2; half=sys.argv[4] if len(sys.argv)>4 else 'tune'
    out=run(C,half=half,every=every,workers=int(sys.argv[5]) if len(sys.argv)>5 else 3); pickle.dump(out,open(f'outputs/claude_agents/lab_m_{which}.pkl','wb')); print(round(time.time()-t),'s'); print(' '*30,'  n=8    12    16    20    24'); table(out,C)
