"""Same 68 image pairs as baselines/claude_formats.py, with images sent at their original size instead of doubled."""
import sys; sys.path[:0]=[".","scripts"]
import json, numpy as np
from pathlib import Path
from baselines import claude_agents as C, claude_formats as F
png = F._png
F._png = lambda a, scale: png(a, 1)
store = Path("outputs/claude_agents"); big = json.loads((store/"grader_formats_opus.json").read_text())
cl = C.Claude(0.40)
try: F.test_grader(cl, ["pair"], 68); small = json.loads((store/"grader_formats.json").read_text()); (store/"grader_formats_small.json").write_text(json.dumps(small))
finally: (store/"grader_formats.json").write_text(json.dumps(big))
print(cl.report(), "per question", round(cl.spent/max(cl.calls,1),5))
t = np.array(big["truth"]); assert small["truth"] == big["truth"]
a, b = [(np.array(x["pair"]) > .5) == t for x in (big, small)]
print("doubled right", a.sum(), "small right", b.sum(), "only doubled", (a & ~b).sum(), "only small", (~a & b).sum(), "same answer", (( np.array(big["pair"])>.5)==(np.array(small["pair"])>.5)).sum())
