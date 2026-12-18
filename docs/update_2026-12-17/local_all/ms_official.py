"""The winner in the official simulator (sem_fastgym/simulator.py), 5 starts per sample. Scores are measured on the images the simulator serves.
The search's first 4 requests come from the saved run; the climb decides live. The simulator has no refusals: it serves a simulated border image.
To keep our stricter rule, such a request is made (it costs a step) but its image is thrown away. A request beyond the border would end the episode;
those are left out and counted."""
import sys,json; sys.path[:0]=[".","local"]
import numpy as np, ms_finish as M, ms_round2 as R2
from ms_search import starts
from ms_perturb import two
from sem_fastgym.simulator import SEMSimulator
class Far(Exception): pass
class Live(M.Scope):
    def __init__(s,v,start,kind): s.best=tuple((a-1)//2 for a in R2.base(v,"mean").shape); s.start=start; s.kind=kind; s.seen={}; s.n=0; s.at=None; s.limit=25; s.sim=SEMSimulator("data/sem_fastgym_v1",volume_ids=[v],max_steps=25,open_world_margin=2); s.img=s.sim.reset(volume_id=v,start=tuple(a-b for a,b in zip(start,s.best)))
    def look(s,p):
        off=tuple(a-b for a,b in zip(p,s.best))
        if not s.sim._inside_open_area(off): raise Far
        img=s.img if s.n==0 else s.sim.acquire(*(int(a-b) for a,b in zip(p,s.start))); s.n+=1; s.at=p
        if s.sim._inside_recorded(off): a,b=two(np.ascontiguousarray(img)); s.seen[p]=float(np.log(a)+np.log(b)-(4*np.log(float(img.mean())) if s.kind=="out" else 0))
        else: s.seen[p]=None
        return s.seen[p]
def main():
    D=starts("all",5)
    for kind,sc in (("out","lmin1.5/mean2+hmin2/mean2"),("in","lmin1.5+hmin2")):
        Q=M.load("final_"+kind); same=steps=far=live=rep=n=0; bad=[]; a=[]; b=[]
        for v in D:
            for o,s in D[v]:
                q=Q[v,o]; i=next((i for i in range(4) if q["imaged"][i] and q["certainty"][i]>=.5),3); r=M.after_search(q,.5,sc,cap=4)
                try:
                    L=Live(v,s,kind); [L.look(tuple(p)) for p in q["asked"][:i+1]]; ans=M.climb(L,tuple(q["favourite"][i]))
                    if ans!=L.at: L.sim.acquire(*(int(x-y) for x,y in zip(ans,s)))
                    z=L.sim.stop()
                except Far: far+=1; continue
                n+=1; ok=z.outcome=="success"; live+=ok; rep+=r[0]; a.append(z.steps); b.append(r[1]); same+=ok==r[0]; steps+=z.steps==r[1]
                if ok!=r[0] or z.steps!=r[1]: bad.append((v,o,z.outcome,z.steps,bool(r[0]),int(r[1])))
        print(f"brightness {kind}: {n} run live, {far} left out | exact live {live}, replay {rep}, same outcome {same}, same image count {steps} | images live {np.mean(a):.2f}, replay {np.mean(b):.2f} | differences {bad[:8]}",flush=True)
if __name__=="__main__": main()
