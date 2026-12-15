import ctrl as C
from common import *
tr = list(env.FOLDS[0]["train"])
jobs = {"full": tr, **{f"in{i}": f[0] for i, f in enumerate(inner_folds(tr))}}
for j in sys.argv[1:]:
    print("job", j, flush=True); C.m2_model(jobs[j])
print("DONE", flush=True)
