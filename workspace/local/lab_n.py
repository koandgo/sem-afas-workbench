import sys,pickle,collections; sys.path[:0]=[".","scripts","local"]
from baselines import guided_search as G
d=G.difficulty(); out=[]
for a in 'ab': out+=pickle.load(open(f'outputs/claude_agents/lab_m_{a}.pkl','rb'))
for name in sys.argv[1:]:
    g=collections.defaultdict(list)
    for o in out:
        if o[2]!=name: continue
        s=next(((n,tuple(int(a-b) for a,b in zip(q,o[5])),round(p,2)) for n,q,im,p in o[6] if im and p>=.6),None)
        g[o[0]].append(s or (o[4],o[3]))
    print(name)
    for v in sorted(g,key=d.get):
        bad=[s for s in g[v] if len(s)==2 or any(s[1])]
        print('  ',v[4:],f"{100*d[v]:.0f}",'images',[s[0] for s in g[v]],'wrong:',bad)
