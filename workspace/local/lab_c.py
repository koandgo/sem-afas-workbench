import sys; sys.path[:0]=[".","scripts"]
import json, numpy as np
from baselines import guided_search as G, agent_net
S=json.load(open('outputs/claude_agents/sets.json')); d=G.difficulty(); tune=sorted({v for v,_ in S['tune']},key=d.get)
E=np.vstack([np.eye(3,dtype=int),-np.eye(3,dtype=int)])
def fields(v):
    t=G.table(v); M=int(t['margin']); sh=G.grid_shape(t); L=lambda a: np.log(np.asarray(a,float)+1e-12)
    f={k[9:]:L(t[k]) for k in t if k.startswith('measure__')}
    z=np.load(f'outputs/feature_tables/oob_beam_lmin_ptot/raw/{v}.npz'); m=int(z['margin'])-M; s=slice(m,-m)
    f['lmin']=L(z['features'][s,s,s,0]); f['ptot']=L(z['features'][s,s,s,1]); f['net']=agent_net.NetGrader(G.fold_of(v),v).score
    zs=lambda a:(a-a.mean())/a.std(); f['lmin+teng']=zs(f['lmin'])+zs(f['tenengrad']); f['lmin+ptot']=zs(f['lmin'])+zs(f['ptot']); f['lmin+net']=zs(f['lmin'])+zs(f['net'])
    f['lmin+teng+net']=f['lmin+teng']+zs(f['net'])
    return f,sh,M
res={}
for v in tune:
    f,sh,M=fields(v); c=G.center(v); inn=tuple(slice(M,M+s) for s in sh)
    for k,a in f.items():
        p=np.array(np.unravel_index(np.argmax(a[inn]),sh))-c
        res.setdefault(k,{})[v]=(int(np.abs(p).sum()),sum(a[tuple(c+M+q)]>=a[tuple(c+M)] for q in E))
print('signal            peak exactly right   | wrong samples (steps off)')
for k,r in sorted(res.items(),key=lambda x:-sum(q[0]==0 for q in x[1].values())): print(f"{k:16s} {sum(q[0]==0 for q in r.values()):2d}/20", {v[4:]:q[0] for v,q in r.items() if q[0]})
