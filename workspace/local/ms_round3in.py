"""Round 3 again with brightness left in: signals may use mean brightness, total power and raw lmin. Same starts and settings."""
import sys; sys.path[:0]=[".","local"]
import ms_search as m
for name,kw in [("in_s8_t1_r3",dict(temper=1.,ridge=3.)),("in_s8_t1_r.3",dict(temper=1.)),("in_s8_t.5_r3",dict(ridge=3.)),("in_s8_t.5_r.3",dict())]:
    try: m.run(name,starts=24,images=8,kind="in",**kw)
    except Exception as e: print("FAILED",name,repr(e)[:300],flush=True); m.torch.cuda.empty_cache()
