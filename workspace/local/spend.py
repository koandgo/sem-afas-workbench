import json,re,collections
g=collections.defaultdict(lambda:[0,0.,0,0])
for l in open('outputs/claude_agents/batch/spend.jsonl'):
    r=json.loads(l); k=re.sub(r' round \d+','',r['tag']); g[k][0]+=r['n']; g[k][1]+=r['usd']; g[k][2]+=r['tokens_in']; g[k][3]+=r['tokens_out']
for k,(n,u,i,o) in g.items(): print(f"{k:44s} {n:5d} questions ${u:.3f}  ${1000*u/max(n,1):.2f}/1000  in {i//max(n,1)} out {o//max(n,1)}")
print('total $%.2f'%sum(x[1] for x in g.values()))
