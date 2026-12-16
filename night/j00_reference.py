"""J00 reference gate + anatomy.  Replays the CACHED v2_stencil models through the fast harness on all 25,346 episodes.
The run FAILS (exit 1) unless it reproduces results/v2_stencil_all40.json, so every later number rests on a checked harness.
Also: budget reruns, landing anatomy, confirmation cost, failure taxonomy, oracle ceilings."""
import json
import sys
import numpy as np
import nlib as L
from nlib import env

JOB = "j00_reference"
REFCFG = {"fin": "ring", "crit": "lv", "pair": "pp", "thr": 0.2, "need_sharper": True}


def main():
    L.legacy_s1()
    L.legacy_pair_tables()
    budgets = [15, 17, 20, 25, 30, 50]
    cfgs = [(f"b{b}", "cv5", "cross2", "cached", "", "cached", REFCFG, b) for b in budgets]
    res = L.replay(cfgs, tag="reference replay")
    R = res["b50"]
    S = L.summ(R)
    ref = json.loads((L.ROOT / "results" / "v2_stencil_all40.json").read_text())
    dmax = max(abs(S["per_volume"][v] - ref["per_volume"][v]["exact_success"]) for v in env.ALL_VOLS)
    dimg = max(abs(S["img_per_vol"][v] - ref["per_volume"][v]["mean_steps"]) for v in env.ALL_VOLS)
    gate = dmax < 1e-9 and dimg < 1e-9
    print(f"GATE exact {S['exact']:.6f} vs {ref['exact_success']:.6f}  images {S['images']:.4f} vs {ref['mean_steps']:.4f}  max per-volume diff {dmax:.2e} / {dimg:.2e}  -> {'PASS' if gate else 'FAIL'}", flush=True)
    np.savez_compressed(L.OUT / JOB / "ref_R.npz" if (L.OUT / JOB).exists() else _mk(), **{f"{b}_{v}": res[f"b{b}"][v] for b in budgets for v in env.ALL_VOLS})

    body = f"**Gate: {'PASS' if gate else 'FAIL'}.** The fast replay harness gives {L.pct(S['exact'], 2)} exact success at {S['images']:.2f} images on all {S['n']} episodes; the repo's stored result is {L.pct(ref['exact_success'], 2)} at {ref['mean_steps']:.2f}. Largest per-volume difference: {dmax:.1e} in success, {dimg:.1e} in images.\n\n"
    body += "This row is the existing `v2_stencil` with its cached models. It uses brightness and context features, so it is the *legacy* reference, not the clean one (see the audit below).\n\n"
    body += "**Success against image budget (true reruns at each budget, legacy reference):**\n\n"
    body += L.md_table(["Budget", "Exact success", "Weak 8", "Other 32", "Mean images", "Ran out of images"],
                       [[b, L.pct(s["exact"]), L.pct(s["weak8"]), L.pct(s["other32"]), f"{s['images']:.2f}", L.pct(s["trunc"])] for b in budgets for s in [L.summ(res[f"b{b}"])]])
    A = np.vstack([R[v] for v in env.ALL_VOLS]).astype(int)
    vol_of = np.concatenate([[v] * len(R[v]) for v in env.ALL_VOLS])
    starts = np.vstack([env.table(v).starts() for v in env.ALL_VOLS])
    succ = A[:, 0] == 0
    lerr = np.abs(A[:, 5:8]).max(1)
    body += "\n**Where the jump lands (legacy reference, all episodes):**\n\n"
    rows = []
    for name, m in [("All", np.ones(len(A), bool)), ("Weak 8 volumes", np.isin(vol_of, L.WEAK8)), ("Other 32", ~np.isin(vol_of, L.WEAK8))]:
        rows.append([name, m.sum()] + [L.pct((lerr[m] == k).mean()) for k in (0, 1, 2)] + [L.pct((lerr[m] > 2).mean()), L.pct(succ[m].mean()), f"{A[m, 1].mean():.2f}"])
    body += L.md_table(["Episodes", "n", "Lands exactly", "1 step off", "2 off", "More", "Final success", "Mean images"], rows)
    body += "\nBy distance of the start from the optimum (largest offset on any axis):\n\n"
    sd = np.abs(starts).max(1)
    body += L.md_table(["Start distance", "n", "Lands exactly", "Within 1", "Final success", "Mean images"],
                       [[d, (sd == d).sum(), L.pct((lerr[sd == d] == 0).mean()), L.pct((lerr[sd == d] <= 1).mean()), L.pct(succ[sd == d].mean()), f"{A[sd == d, 1].mean():.2f}"] for d in range(0, 6) if (sd == d).any()])
    body += "\nPer axis: " + ", ".join(f"{n} exact {L.pct((A[:, 5 + a] == 0).mean())}, mean error {A[:, 5 + a].mean():+.2f}" for a, n in enumerate(["focus", "stig x", "stig y"])) + ".\n"
    fin_imgs = A[:, 1] - 8
    body += "\n**Where the finish images go:**\n\n"
    body += L.md_table(["Landing error", "Share of episodes", "Mean finish images", "Success"],
                       [[k if k < 3 else "3+", L.pct(m.mean()), f"{fin_imgs[m].mean():.2f}", L.pct(succ[m].mean())] for k in range(4) for m in [(lerr == k) if k < 3 else (lerr >= 3)]])
    fo = A[:, 8]
    conf = (A[:, 1] - fo)[succ & (fo > 0)]
    body += f"\nIn successful episodes, {conf.mean():.2f} images on average are taken after the controller's best position is already the optimum (pure confirmation), which is {L.pct(conf.sum() / A[succ, 1].sum())} of all images in successful episodes.\n"
    fail = ~succ
    ferr = np.abs(A[:, 2:5])
    body += "\n**Failures** ({} episodes, {} in the weak 8 volumes):\n\n".format(fail.sum(), (fail & np.isin(vol_of, L.WEAK8)).sum())
    body += L.md_table(["Kind", "Share of failures"], [
        ["Optimum never imaged", L.pct((fail & (A[:, 10] == 0)).sum() / fail.sum())],
        ["Optimum imaged but not kept", L.pct((fail & (A[:, 10] == 1)).sum() / fail.sum())],
        ["Stopped 1 step away (any axis)", L.pct((fail & (ferr.max(1) == 1)).sum() / fail.sum())],
        ["Final error on one axis only", L.pct((fail & ((ferr > 0).sum(1) == 1)).sum() / fail.sum())],
        ["Final error on two or three axes (diagonal)", L.pct((fail & ((ferr > 0).sum(1) >= 2)).sum() / fail.sum())],
        ["Left the area", L.pct((A[:, 0] == 2).sum() / fail.sum())], ["Ran out of images", L.pct((A[:, 0] == 3).sum() / fail.sum())]])
    body += "\n**Ceilings implied by the landing (legacy reference):** a perfect finish whenever the jump lands within 1 step would give {}; within 2 steps, {}. The optimum is among the imaged positions in {} of episodes.\n".format(
        L.pct((lerr <= 1).mean()), L.pct((lerr <= 2).mean()), L.pct((A[:, 10] == 1).mean()))
    body += "\n**Per-volume success (legacy reference), lowest 12:** " + ", ".join(f"{v} {L.pct(s, 0)}" for v, s in sorted(S["per_volume"].items(), key=lambda kv: kv[1])[:12]) + ".\n"
    L.write_section(JOB, 1, "Reference run and harness check (J00)", body)
    L.save_json(JOB, "summary.json", {"gate": gate, **{f"b{b}": L.summ(res[f"b{b}"]) for b in budgets}})
    if not gate:
        sys.exit(1)


def _mk():
    (L.OUT / JOB).mkdir(parents=True, exist_ok=True)
    return L.OUT / JOB / "ref_R.npz"


if __name__ == "__main__":
    main()
