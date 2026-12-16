"""J01 clean reference + quirk audit.  Retrains the v2_stencil recipe (cross probes -> jump -> ring finish) under four
feature arms (legacy / no brightness / no context / clean = neither), under the 5 folds and with whole acquisition days
held out, and measures (never uses) the size of each dataset quirk."""
import os
import numpy as np
import nlib as L
from nlib import env

JOB = "j01_clean"
SMOKE = os.environ.get("NIGHT_SMOKE") == "1"
REF = {"fin": "ring", "crit": "lv", "pair": "pp", "thr": 0.2, "need_sharper": True}
ARMS = ["legacy", "nobright", "noctx", "clean"]
ARMNAME = {"legacy": "Legacy features (brightness + context), retrained", "nobright": "No brightness features", "noctx": "No context", "clean": "Clean (neither)"}


def margin_task(task):
    """AUC of 'is this frame a synthetic margin frame' from clean single-image features, model trained on other volumes."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    name, tr, va = task
    rng = np.random.default_rng(0)

    def data(vols, cap):
        X, Y = [], []
        for v in vols:
            t = env.table(v)
            idx = rng.choice(len(t.off), min(cap, len(t.off)), replace=False)
            X.append(t.F[idx][:, L.F0["clean"]]); Y.append(~t.recorded[idx])
        return np.vstack(X), np.concatenate(Y)
    X, Y = data(tr, 600)
    m = HistGradientBoostingClassifier(max_iter=80, random_state=0).fit(X, Y)
    Xv, Yv = data(va, 4000)
    return name, float(roc_auc_score(Yv, m.predict_proba(Xv)[:, 1]))


def main():
    it = 25 if SMOKE else 200
    tag = "_smoke" if SMOKE else ""
    W = 3 if SMOKE else 8
    if SMOKE:
        raise SystemExit("smoke mode not supported for j01; it is cheap enough to run for real")
    L.legacy_s1(); L.legacy_pair_tables()
    L.s1_run("cv5", ["cross2"], ARMS, it=it, workers=W)
    L.s1_run("cv5", ["cross2"], ["clean"], it=it, interior=True, tag="_int", workers=W)
    L.s1_run("lso", ["cross2"], ["clean", "legacy"], it=it, workers=W)
    L.pair_run("cv5", ARMS, workers=W)
    L.pair_run("lso", ["clean", "legacy"], workers=W)

    cfgs = [("cached", "cv5", "cross2", "cached", "", "cached", REF, 50)]
    cfgs += [(a, "cv5", "cross2", a, "", a, REF, 50) for a in ARMS]
    cfgs += [("clean_b25", "cv5", "cross2", "clean", "", "clean", REF, 25), ("legacy_b25", "cv5", "cross2", "legacy", "", "legacy", REF, 25)]
    cfgs += [("lso_clean", "lso", "cross2", "clean", "", "clean", REF, 50), ("lso_legacy", "lso", "cross2", "legacy", "", "legacy", REF, 50)]
    cfgs += [("clean_int", "cv5", "cross2", "clean", "_int", "clean", REF, 50)]
    cfgs += [("clean_lvonly", "cv5", "cross2", "clean", "", "clean", {"fin": "ring", "crit": "lv", "pair": None}, 50)]
    cfgs += [("Q_f136", "cv5", "cross2", "clean", "", "clean", {"fin": "ring", "crit": "QUIRK_f136", "pair": None}, 50),
             ("Q_f136_pair", "cv5", "cross2", "clean", "", "clean", {**REF, "crit": "QUIRK_f136"}, 50),
             ("Q_f134", "cv5", "cross2", "clean", "", "clean", {"fin": "ring", "crit": "QUIRK_f134", "pair": None}, 50)]
    res = L.replay(cfgs, tag="audit replay")
    S = {k: L.summ(v) for k, v in res.items()}
    np.savez_compressed(L.OUT / JOB / "R.npz" if (L.OUT / JOB).exists() else mk(), **{f"{k}__{v}": R for k, d in res.items() for v, R in d.items()})

    def diff(a, b):
        d = L.boot_diff(res[a], res[b])
        return f"{100 * d[0]:+.1f} points (95% interval {100 * d[1]:+.1f} to {100 * d[2]:+.1f}; better in {d[6]} volumes, worse in {d[7]})"

    # ---- landing tables
    body = "This job retrains the existing recipe (6 probes at ±2, jump, six-neighbour finish) with the suspect inputs removed, so every later experiment has a clean baseline.\n\n"
    body += "**The jump, by feature set** (5 folds, all starts):\n\n"
    rows = []
    for a in ARMS:
        st = L.landing_stats(L.s1_load("cv5", "cross2", a))
        rows.append([ARMNAME[a], L.pct(st["exact"]), L.pct(st["w1"]), L.pct(st["w2"])] + [L.pct(x) for x in st["ax_exact"]])
    for a in ("clean", "legacy"):
        st = L.landing_stats(L.s1_load("lso", "cross2", a))
        rows.append([ARMNAME[a] + ", whole days held out", L.pct(st["exact"]), L.pct(st["w1"]), L.pct(st["w2"])] + [L.pct(x) for x in st["ax_exact"]])
    body += L.md_table(["Feature set", "Lands exactly", "Within 1 step", "Within 2 steps", "Focus exact", "Stig x exact", "Stig y exact"], rows)
    body += "\n**End to end** (jump plus the unchanged six-neighbour finish, 50-image budget):\n\n"
    rows = [L.e2e_row("Existing v2_stencil, cached models (legacy)", S["cached"])]
    rows += [L.e2e_row(ARMNAME[a], S[a]) for a in ARMS]
    rows += [L.e2e_row("Clean, sharpness only (no pair check)", S["clean_lvonly"]), L.e2e_row("Clean, whole days held out", S["lso_clean"]),
             L.e2e_row("Legacy, whole days held out", S["lso_legacy"]), L.e2e_row("Clean, 25-image budget", S["clean_b25"]), L.e2e_row("Legacy, 25-image budget", S["legacy_b25"])]
    body += L.md_table(L.E2E_HEAD, rows)
    body += f"\n- Clean versus legacy (both retrained, same episodes): {diff('clean', 'legacy')}.\n"
    body += f"- Clean with whole days held out versus clean under the 5 folds: {diff('lso_clean', 'clean')}.\n"
    body += f"- Legacy with whole days held out versus legacy under the 5 folds: {diff('lso_legacy', 'legacy')}.\n"
    body += f"- Pair check on versus off (clean): {diff('clean', 'clean_lvonly')}.\n"
    body += "\n**The clean reference for the rest of this report is the row \"Clean (neither)\": {} exact success at {:.2f} images.** Later tables compare against it on identical episodes.\n".format(L.pct(S["clean"]["exact"]), S["clean"]["images"])
    body += "\nPer-volume success for the weak volumes and the largest movers (legacy retrained / clean / clean with days held out):\n\n"
    mv = sorted(env.ALL_VOLS, key=lambda v: -abs(S["clean"]["per_volume"][v] - S["legacy"]["per_volume"][v]))[:6]
    vs = list(dict.fromkeys(L.WEAK8 + mv))
    body += L.md_table(["Volume", "Legacy", "Clean", "Clean, days held out"], [[v, L.pct(S["legacy"]["per_volume"][v], 0), L.pct(S["clean"]["per_volume"][v], 0), L.pct(S["lso_clean"]["per_volume"][v], 0)] for v in vs])
    L.save_json(JOB, "summary.json", S)

    # ---- quirk measurements (reported only)
    q = "### Measured in the audit job (J01)\n\n"
    q += "**How much the existing controller leans on the suspect inputs.** Same recipe, retrained with inputs removed:\n\n"
    q += L.md_table(["Inputs removed", "Exact success", "Change against legacy (retrained)"], [[ARMNAME[a], L.pct(S[a]["exact"]), diff(a, "legacy") if a != "legacy" else "reference"] for a in ARMS])
    q += f"\nHolding out whole acquisition days changes the legacy controller by {diff('lso_legacy', 'legacy')} and the clean one by {diff('lso_clean', 'clean')}. A large drop means the 5-fold number partly reflects same-day siblings in training.\n\n"
    q += "**What the brightness quirk would be worth in the finish (measured, not used).** Clean jump, then the six-neighbour finish with a different comparison score:\n\n"
    q += L.md_table(["Finish score", "Exact success", "Weak 8", "Other 32", "vol_16", "vol_17", "vol_14"],
                    [[n, L.pct(S[k]["exact"]), L.pct(S[k]["weak8"]), L.pct(S[k]["other32"])] + [L.pct(S[k]["per_volume"][v], 0) for v in ("vol_16", "vol_17", "vol_14")]
                     for n, k in [("Normalised variance (clean, in use)", "clean_lvonly"), ("Total power, feature 136 (QUIRK)", "Q_f136"), ("Total power + pair check (QUIRK)", "Q_f136_pair"), ("Mean brightness alone, feature 134 (QUIRK)", "Q_f134")]])
    q += "\nIf \"mean brightness alone\" finds the optimum at all, that is the acquisition-order drift speaking, not image quality.\n\n"
    # margin strata
    rows = []
    pat = L.PATTERNS["cross2"]
    for name, tg in [("Clean, trained on all starts", ""), ("Clean, trained only on starts whose probes stay on recorded frames", "_int")]:
        U = L.s1_load("cv5", "cross2", "clean", tg)
        for lab, want in [("no probe in the margin", False), ("at least one probe in the margin", True)]:
            ex, w1, n = [], [], 0
            for v in env.ALL_VOLS:
                t = env.table(v)
                s = t.starts()
                inm = np.any([~t.recorded[t.rows(s + p)] for p in pat], 0)
                land, ok = L.landing(v, U[v])
                c = np.abs(land[inm == want]).max(1)
                ex.append((c == 0).sum()); w1.append((c <= 1).sum()); n += len(c)
            rows.append([name, lab, n, L.pct(sum(ex) / n), L.pct(sum(w1) / n)])
    q += "**Synthetic margin frames.** Landing accuracy split by whether any of the six probes fell on a synthetic frame (edge starts):\n\n"
    q += L.md_table(["Jump model", "Starts", "n", "Lands exactly", "Within 1 step"], rows)
    q += f"\nEnd to end, the model that never saw a margin frame in training scores {L.pct(S['clean_int']['exact'])} against {L.pct(S['clean']['exact'])} ({diff('clean_int', 'clean')}). If edge starts land *better* than interior starts for the all-starts model, or the gap between the two models is large on edge starts, the model is reading the synthetic frames.\n\n"
    auc = L.pmap(margin_task, [(n, tr, va) for n, tr, va in L.splits("cv5")], 5, "margin detector")
    q += "A classifier trained on other volumes can tell a synthetic margin frame from a recorded one, using clean single-image features, with area under the ROC curve {} (per fold: {}). 0.5 would mean undetectable.\n".format(
        f"{np.mean([a for _, a in auc]):.3f}", ", ".join(f"{a:.3f}" for _, a in sorted(auc)))
    L.write_section(JOB, 1, "Clean reference and what the quirks are worth (J01)", body, quirks=q)


def mk():
    (L.OUT / JOB).mkdir(parents=True, exist_ok=True)
    return L.OUT / JOB / "R.npz"


if __name__ == "__main__":
    main()
