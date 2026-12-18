"""How good is the formula already at the grader's question, and where is it unsure? Tuning half."""
import sys; sys.path[:0]=[".","scripts","local"]
import json,pickle,numpy as np
from baselines import guided_search as G, agent_net
def pairs(half='tune',cfg='plain'):
    out=pickle.load(open(f'outputs/claude_agents/states_{half}.pkl','rb')); rows=[]; seen=set()
    for o in out:
        if o['cfg']!=cfg or not o['rows']: continue
        v=o['v'];t=G.table(v);m=int(t['margin']);f=lambda k,q:float(np.log(t['measure__'+k][tuple(int(a)+m for a in q)])); net=agent_net.NetGrader(G.fold_of(v),v)
        last=o['rows'][-1][5]; r2=lambda q:sum((a-b)**2 for a,b in zip(q,o['c']))
        for n in range(4,min(len(last),20)):
            new=tuple(last[n]); old=tuple(max(last[:n],key=lambda q:f('lmin',q)))
            if r2(new)==r2(old) or (v,new,old) in seen: continue
            seen.add((v,new,old)); rows.append(dict(v=v,a=new,b=old,y=r2(new)<r2(old),c=o['c'],g={**{k:f(k,new)-f(k,old) for k in ('lmin','tenengrad','ptot')},'net':net.at(net.score,new)-net.at(net.score,old)}))
    return rows
if __name__=="__main__":
    R=pairs(); y=np.array([r['y'] for r in R]); g={k:np.array([r['g'][k] for r in R]) for k in R[0]['g']}
    print(len(R),'distinct pairs; new better',y.mean().round(3))
    for n in g: print(' ',n,'accuracy',((g[n]>0)==y).mean().round(3))
    a=np.abs(g['lmin'])
    for lo,hi in ((0,.02),(.02,.05),(.05,.1),(.1,.2),(.2,9)):
        k=(a>=lo)&(a<hi); print(f'  lmin gap {lo}-{hi}: {k.sum()} pairs,',{n:((g[n][k]>0)==y[k]).mean().round(2) for n in g})
