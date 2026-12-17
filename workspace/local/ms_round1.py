"""Round 1 on the choosing days, 8 starts per sample: one change at a time from mix3."""
import sys; sys.path[:0]=[".","local"]
import ms_search as m
for name,kw in [("mix1",dict(k=1)),("mix3_stretch",dict(stretch=(.7,1.,1.4))),("mix3_temper25",dict(temper=.25)),("mix3_temper100",dict(temper=1.)),("mix6",dict(k=6)),("mix3_ridge3",dict(ridge=3.)),("mix3_lmin",dict(signals="mix+lmin2_mean")),("lmin_allmaps_flips",dict(signals="lmin2_mean",flips=True,size=2))]:
    try: m.run(name,starts=8,**kw)
    except Exception as e: print("FAILED",name,repr(e)[:300],flush=True); m.torch.cuda.empty_cache()
