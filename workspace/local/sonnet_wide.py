"""New search + Sonnet check on 60 random starts from each of the 40 samples, half-price batches, hard spending cap.
Same settings as the earlier 120-start run (sonnet:medium:review:pics=1,sure=.75). Resumable: one result file per block of 160."""
import sys; sys.path[:0]=[".","scripts","local"]
import json,time,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from baselines import guided_search as G, landscape_bo as L, claude_search as CS, bench
from baselines.claude_batch import Batch
from baselines.episode import all_starts
OUT=Path('outputs/claude_agents/sonnet_wide'); BUDGET=19.8; BLOCK=1.6; PER,ROUNDS,WORKERS=20,3,3
P={k:tuple(v) if isinstance(v,list) else v for k,v in json.load(open('outputs/claude_agents/final.json')).items()}
def picks(fold,r):
    out=[]
    for v in bench.active().fold(fold)['val']:
        s=all_starts(G.table(v)); i=np.random.default_rng([2026,int(v[4:])]).permutation(len(s))[PER*r:PER*(r+1)]; out+=[(v,tuple(int(x) for x in s[j])) for j in i]
    return out
def block(a):
    fold,r,cap=a; t=time.time(); B=Batch(cap,log=lambda m:print(f'f{fold} r{r}',m,flush=True)); S=picks(fold,r)
    runs=[L.Run(v,at,25,{**P,'images':24,'stop':1.1},review=CS.Asker(.4)) for v,at in S]; print(f'f{fold} r{r}: {len(runs)} searches reached their first question, {time.time()-t:.0f} s',flush=True)
    tag=f'wide sonnet f{fold} r{r}'; CS.play(runs,'sonnet','medium',B,tag=tag,pictures=1,sure=.75)
    usd=sum(x['usd'] for x in map(json.loads,B.ledger.open(encoding='utf-8')) if x['tag'].startswith(tag))
    json.dump(dict(fold=fold,r=r,usd=usd,summary=CS.summary(runs),runs=CS.dump(runs)),open(OUT/f'f{fold}_r{r}.json','w')); x=CS.summary(runs)
    return f"f{fold} r{r} DONE: {100*x['success']:.1f}% in {x['images']:.1f} images, ${usd:.2f}, {(time.time()-t)/60:.0f} min"
if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True); f=OUT/'start_spend.json'; B=Batch(1e9)
    if not f.is_file(): f.write_text(json.dumps(B.spent))
    base=json.loads(f.read_text()); cap=base+BUDGET; print(f'spent before ${base:.2f}; this run may spend ${BUDGET}',flush=True)
    todo=[(k,r,cap) for r in range(ROUNDS) for k in range(5) if not (OUT/f'f{k}_r{r}.json').is_file()]; live={}
    with ProcessPoolExecutor(WORKERS) as pool:
        while todo or live:
            # A block only starts if every block already running, plus this one, still fits in the budget.
            while todo and len(live)<WORKERS and B.spent+BLOCK*(len(live)+1)<=cap: a=todo.pop(0); live[pool.submit(block,a)]=a
            if not live: print('not enough budget left for another block;',len(todo),'blocks not run',flush=True); break
            for d in wait(live,return_when=FIRST_COMPLETED).done:
                a=live.pop(d)
                try: print(d.result(),f'| new spending ${B.spent-base:.2f}',flush=True)
                except Exception as e: print('BLOCK FAILED',a[:2],type(e).__name__,str(e)[:300],flush=True)
    print(f'finished, new spending ${B.spent-base:.2f}',flush=True)
