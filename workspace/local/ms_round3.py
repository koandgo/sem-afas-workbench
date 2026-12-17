"""Round 3, choosing days, 24 starts per sample: settings of the short search in front of the climb (only its first 8 requests are needed)."""
import sys; sys.path[:0]=[".","local"]
import ms_search as m
for name,kw in [("s8_t1_r3",dict(temper=1.,ridge=3.)),("s8_t1_r.3",dict(temper=1.)),("s8_t.5_r3",dict(ridge=3.)),("s8_t.5_r.3",dict())]:
    try: m.run(name,starts=24,images=8,**kw)
    except Exception as e: print("FAILED",name,repr(e)[:300],flush=True); m.torch.cuda.empty_cache()
