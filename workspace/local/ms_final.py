"""Runs the frozen finalists and the checks. GPU part only: the first 6 requests of each trained search."""
import sys; sys.path[:0]=[".","local"]
import ms_search as m
K=dict(split="all",starts=999,images=6,temper=1.,ridge=.3)
for name,kw in [("final_out",{}),("final_in",dict(kind="in")),("final_out_seed1",dict(seed=1)),("final_out_raster",dict(train="raster")),("final_in_raster",dict(train="raster",kind="in"))]:
    try: m.run(name,**{**K,**kw})
    except Exception as e: print("FAILED",name,repr(e)[:300],flush=True); m.torch.cuda.empty_cache()
