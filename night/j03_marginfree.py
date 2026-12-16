"""J03 margin-free view.  84% of starts have at least one +/-2 probe on a synthetic margin frame, and those frames are
perfectly detectable, so the jump model can read the lattice edge.  This job measures (a) how much offset information
the 'which probes are synthetic' flags carry on their own, and (b) how the probe patterns rank when neither training
nor evaluation touches a synthetic frame."""
import numpy as np
import nlib as L
from nlib import env

JOB = "j03_marginfree"
REF = {"fin": "ring", "crit": "lv", "pair": "pp", "thr": 0.2, "need_sharper": True}
PATS = ["cross2", "z2", "xy2", "z2_xp_yp", "xy2_zp", "zp_xp_yp", "z2_dd", "tetra", "cross1", "z2_xy1"]
import j02_patterns as J2


def flags(t, s):
    return np.stack([~t.recorded[t.rows(s + p)] for p in L.PATTERNS["cross2"]], 1).astype(np.float32)


def flag_task(task):
    """Jump model that sees ONLY which of the six probes are synthetic (no image content at all)."""
    name, tr, va = task
    X = np.vstack([flags(env.table(v), env.table(v).starts()) for v in tr])
    Y = np.vstack([env.table(v).starts() for v in tr]).astype(float)
    ms = [L.hgb_reg(60).fit(X, Y[:, a]) for a in range(3)]
    return {v: np.stack([m.predict(flags(env.table(v), env.table(v).starts())) for m in ms], 1) for v in va}


def main():
    res = L.pmap(flag_task, L.splits("cv5"), 5, "flags-only jump")
    Uf = {v: u for d in res for v, u in d.items()}
    sf, sc = L.landing_stats(Uf), L.landing_stats(L.s1_load("cv5", "cross2", "clean"))
    q = "### How much the synthetic margin frames give away (J03)\n\n"
    q += "A jump model that sees no image content at all, only which of the six probes landed on a synthetic frame, compared with the clean image-based jump:\n\n"
    q += L.md_table(["Jump model input", "Lands exactly", "Within 1 step", "Within 2 steps", "Mean error per axis (steps)"],
                    [["Only the six 'probe is synthetic' flags", L.pct(sf["exact"]), L.pct(sf["w1"]), L.pct(sf["w2"]), " / ".join(f"{x:.2f}" for x in sf["ax_mae"])],
                     ["Clean image features (in use)", L.pct(sc["exact"]), L.pct(sc["w1"]), L.pct(sc["w2"]), " / ".join(f"{x:.2f}" for x in sc["ax_mae"])],
                     ["No information (always predict the centre of mass)", "", "", "", " / ".join(f"{np.abs(np.vstack([env.table(v).starts() for v in env.ALL_VOLS])[:, a]).mean():.2f}" for a in range(3))]])
    q += "\nThe flags are real information in this benchmark (the optimum is the lattice centre, so knowing an edge is near gives the direction). A model trained on all starts can pick this up from the frames themselves. It is not something a real microscope offers. The margin-free table in theme 2 shows what remains without it.\n"

    # interior-only models and evaluation on starts whose cross2 probes are all recorded frames
    L.s1_run("cv5", PATS, ["clean"], interior=True, tag="_int", workers=8)
    L.s1_run("cv5", PATS, ["clean"], workers=8)
    keep = {}
    for v in env.ALL_VOLS:
        t = env.table(v)
        s = t.starts()
        keep[v] = ~flags(t, s).any(1).astype(bool)
    cfgs = [(f"{p}{tg}", "cv5", p, "clean", tg, "clean", REF, 50) for p in PATS for tg in ("", "_int")]
    rep = L.replay(cfgs, tag="margin-free replay")
    rows = []
    for p in PATS:
        r = [J2.DESC[p], len(L.PATTERNS[p]) + 2]
        for tg in ("_int", ""):
            U = L.s1_load("cv5", p, "clean", tg)
            Ls = np.vstack([L.landing(v, U[v])[0][keep[v]] for v in env.ALL_VOLS])
            c = np.abs(Ls).max(1)
            A = np.vstack([rep[f"{p}{tg}"][v][keep[v]] for v in env.ALL_VOLS])
            r += [L.pct((c == 0).mean()), L.pct((c <= 1).mean()), L.pct((A[:, 0] == 0).mean()), f"{A[:, 1].mean():.2f}"]
        rows.append(r)
    n = int(sum(k.sum() for k in keep.values()))
    sd = np.concatenate([np.abs(env.table(v).starts()[keep[v]]).max(1) for v in env.ALL_VOLS])
    body = (f"**Margin-free view of the probe patterns.** Evaluated only on the {n} starts ({L.pct(n / 25346)} of all) whose ±2 probes all stay on recorded frames. "
            f"These are starts close to the optimum (largest offset: {', '.join(f'{d} steps {L.pct((sd == d).mean(), 0)}' for d in range(0, 4))}), so absolute numbers are not comparable with the all-starts tables; compare rows within this table. "
            "\"Trained margin-free\" models never saw a synthetic frame; \"trained on all starts\" are the models from the main table.\n\n")
    body += L.md_table(["Probe pattern", "Images to landing", "Lands exactly (trained margin-free)", "Within 1 (margin-free)", "Exact success end to end (margin-free)", "Mean images (margin-free)",
                        "Lands exactly (trained on all starts)", "Within 1 (all starts)", "Exact success end to end (all starts)", "Mean images (all starts)"], rows)
    body += "\nIf the ranking of patterns here matches the all-starts ranking, the conclusions about probe patterns do not depend on reading the lattice edge.\n"
    L.save_json(JOB, "summary.json", {"flags_only": sf, "clean": sc, "rows": rows})
    L.write_section(JOB, 2, "Probe patterns without synthetic frames (J03)", body, quirks=q)


if __name__ == "__main__":
    main()
