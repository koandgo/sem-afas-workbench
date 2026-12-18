"""Record the learned-prior search (alone and with Haiku's stop review) on the four demo samples."""
import sys; sys.path[:0]=[".","scripts","local"]
import json,numpy as np
import demo_viewer as demo
from baselines import guided_search as G, landscape_bo as L, claude_search as CS
from baselines.claude_batch import Batch
from sem_fastgym import SEMSimulator
P={k:tuple(v) if isinstance(v,list) else v for k,v in json.load(open('outputs/claude_agents/final.json')).items()}
sim=SEMSimulator('data/sem_fastgym_v1'); B=Batch(25.0); out=[]
for v,start in demo.picks(sim):
    c=G.center(v); at=tuple(int(a) for a in c+np.array(start))
    for mode in ('landscape','landscape+haiku'):
        rev=mode.endswith('haiku'); r=L.Run(v,at,25,{**P,'images':24,'stop':1.1 if rev else .8},review=CS.Asker(.4) if rev else None)
        X=[]; said={}
        if rev: CS.play([r],'haiku','medium',B,live=True,tag='demo review',pictures=1,sure=.75)
        path=r.images; 
        for n,q,im,p in r.trace: said[n]=[f"Search: {100*p:.0f}% sure the best setting is the one from image {path.index(tuple(q))+1}." if tuple(q) in path[:n] else f"Search: the best setting is most likely one it hasn't tried yet ({100*p:.0f}% sure)."]
        for n,q,p,a,b in getattr(r,'reviews',[]):
            said[n].append(f"Haiku's check: {100*float(a['A']):.0f}% sure. Together {100*b:.0f}%, so "+("stop." if b>=.75 else "keep going."))
        off=[int(x) for x in np.subtract(r.final,c)]
        out.append(dict(volume=v,grade=False,advise=False,history=False,trained=mode,outcome=r.outcome,images=r.steps,final=off,steps_off=sum(map(abs,off)),path=[[int(x) for x in np.subtract(q,c)] for q in path],grades=[],advice=[],said=said))
        print(v,mode,r.outcome,r.steps,'images')
json.dump(out,open('outputs/claude_agents/demo_landscape.json','w'))
