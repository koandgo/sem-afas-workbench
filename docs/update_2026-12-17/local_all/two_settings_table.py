"""Final table from outputs/claude_agents/two_settings.json: every row as mean ± SD between the 40 per-sample averages, and
ours minus RL retrained on the same rules. Also writes the means and SDs into the file."""
import json,numpy as np
J=json.load(open("outputs/claude_agents/two_settings.json")); VS=[f"vol_{i:02d}" for i in range(1,41)]; NUM=np.arange(1,41)
GR={"all":NUM>0,"1-13":NUM<=13,"14-40":NUM>=14,"no 14,16,17":~np.isin(NUM,(14,16,17))}; T={k:np.array([r["per"][v] for v in VS]) for k,r in J.items()}
for k,t in T.items(): J[k]["mean"]=dict(zip(("success","images"),t.mean(0).round(5).tolist())); J[k]["sd"]=dict(zip(("success","images"),t.std(0,ddof=1).round(5).tolist()))
open("outputs/claude_agents/two_settings.json","w").write(json.dumps(J,indent=1))
def ci(d): b=d[np.random.default_rng(0).integers(len(d),size=(5000,len(d)))].mean(1); return 100*np.percentile(b,[2.5,97.5])
for k,t in T.items(): print(f"{k:24s} {J[k]['starts']:5d} starts | "+" | ".join(f"{g} {100*t[m,0].mean():.1f} ± {100*t[m,0].std(ddof=1):.1f} % in {t[m,1].mean():.1f} ± {t[m,1].std(ddof=1):.1f}" for g,m in GR.items()))
print()
for k,t in T.items():
    r="rl recorded "+("corrected" if "corrected" in k else "raw")
    if k.startswith("rl") or r not in T: continue
    print(f"{k:24s} minus {r}: "+" | ".join("{} {:+.1f} ({:+.0f} to {:+.0f})".format(g,100*(t-T[r])[m,0].mean(),*ci((t-T[r])[m,0])) for g,m in GR.items())+f" | images {(t-T[r])[:,1].mean():+.1f} | better on {int(((t-T[r])[:,0]>0).sum())} of 40 samples")
