import sys; sys.path[:0]=[".","scripts"]
import json, numpy as np, collections
from baselines import guided_search as G, agent_net
out=json.load(open('outputs/claude_agents/lab_a.json')); d=G.difficulty(); S=json.load(open('outputs/claude_agents/sets.json'))
tune=sorted({v for v,_ in S['tune']},key=d.get)
R={(v,tuple(a)):r for (v,a),r in G.rl_results(50).items()}
rs=[o for o in out if o[2]=='ga']
print('sample RL25 RL50 | ga@24 ga@48 | final dist of misses | formula peak offset, net peak offset (recorded grid)')
for v in tune:
    t=G.table(v); M=int(t['margin']); f=np.asarray(t['measure__tenengrad']); sh=G.grid_shape(t); inn=tuple(slice(M,M+s) for s in sh); c=G.center(v)
    pk=lambda a: (np.array(np.unravel_index(np.argmax(a[inn]),sh))-c).tolist()
    n=agent_net.NetGrader(G.fold_of(v),v).score
    # rank of the best setting under each score; number of neighbours beating it
    nb=lambda a: sum(a[tuple(c+M+q)]>=a[tuple(c+M)] for q in np.vstack([np.eye(3,dtype=int),-np.eye(3,dtype=int)]))
    mine=[o for o in rs if o[0]==v]; tr=lambda o,k: next(([abs(i) for i in x[1:4]] for x in o[5] if x[0]==k),[9,9,9])
    miss=[sum(tr(o,48)) for o in mine if sum(tr(o,48))]
    print(v[4:],f"{100*d[v]:3.0f} {100*np.mean([np.mean([q[0] for q in R[v,tuple(o[1])]]) for o in mine]):3.0f} | {100*np.mean([sum(tr(o,24))==0 for o in mine]):3.0f} {100*np.mean([sum(tr(o,48))==0 for o in mine]):3.0f} |",miss,'|',pk(f),nb(f),'|',pk(n),nb(n), 'grid',sh)
# all 40: does formula/net peak agree with the expert
x=[]
for v in d:
    t=G.table(v); M=int(t['margin']); sh=G.grid_shape(t); inn=tuple(slice(M,M+s) for s in sh); c=G.center(v)
    row=[v]
    for a in [np.asarray(t['measure__tenengrad']),np.asarray(t['measure__normvar']),agent_net.NetGrader(G.fold_of(v),v).score]:
        p=np.array(np.unravel_index(np.argmax(a[inn]),sh))-c; row.append(int(np.abs(p).sum()))
    x.append(row)
for i,n in ((1,'tenengrad'),(2,'normvar'),(3,'net')): print(n,'global peak steps from expert setting:',collections.Counter(r[i] for r in x))
v0=[k for k in out if k[2]=='ga']; vis=[any((list(x[1:4])==[0,0,0]) for x in o[5]) for o in v0]
print('ever answered best',np.mean(vis))
