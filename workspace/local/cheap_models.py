"""Same 68 image pairs as baselines/claude_formats.py, asked of cheaper Claude models."""
import sys; sys.path[:0]=[".","scripts"]
import json, numpy as np
from pathlib import Path
from baselines import claude_agents as C, claude_formats as F
class NoFallback:
    """Claude Haiku has no server-side fallback, so those two arguments are dropped."""
    def __init__(self, c): self.c = c; self.beta = self; self.messages = self
    def create(self, betas=None, fallbacks=None, **k): return self.c.messages.create(**k)
store = Path("outputs/claude_agents"); keep = (store/"grader_formats_opus.json").read_bytes()
for name, i, o in (("claude-haiku-5-5", .1, .5), ("claude-sonnet-5-5", 2, 10)):
    C.MODEL, C.USD_IN, C.USD_OUT = name, i/1e6, o/1e6
    cl = C.Claude(0.45)
    if "haiku" in name: cl._client = NoFallback(cl.client)
    print(name); 
    try: F.test_grader(cl, ["pair"], 68); (store/f"grader_formats_{name}.json").write_bytes((store/"grader_formats.json").read_bytes()); print(cl.report())
    except Exception as e: print(type(e).__name__, str(e)[:300])
    finally: (store/"grader_formats.json").write_bytes(keep)
