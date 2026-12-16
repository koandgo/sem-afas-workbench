"""J27: can recording order be read from the difference features the stencil and ranker see?  (Part of PLAN step 6b.)

A model is given the feature difference between two neighbouring recorded frames and asked which was recorded first.
Nothing here feeds a controller: it is a measurement.

Two training sets, so that "recorded first" cannot be learned as "closer to the optimum":
  raster      pairs from raster-ordered volumes (vol_01 to 13): the earlier frame is the closer one on one side of the
              optimum and the further one on the other side
  one-shell   pairs from shell-ordered volumes (vol_14 to 40) with both frames in the same acquisition shell
A model never scores a volume recorded on a day it trained on.

Three kinds of test pair: raster pairs, one-shell pairs, and pairs that span two shells (there the earlier frame is
always the closer one, which is the case the stencil meets). 50% is chance.

Feature sets: everything the stencil sees (134 differences), each group of those on its own, and brightness only
(features 134 and 136, which no new model is given) as a reference.

About 5 minutes on 16 threads.  Output: out/j27_ordercue/section.md and summary.json.
"""
import time
import numpy as np
import nlib as L
from nlib import env, E
import j19_order as O

JOB = "j27_ordercue"
RA, SH = [f"vol_{i:02d}" for i in range(1, 14)], [f"vol_{i:02d}" for i in range(14, 41)]
RAD = 3                                                    # frames within 3 steps of the optimum on every knob (all volumes have these)
FSETS = [("all", "Everything the stencil sees (134 differences)", L.DIFF), ("radial", "Radial spectrum bands (0 to 19)", np.r_[0:20]),
         ("sectors", "Polar sectors (20 to 115)", np.r_[20:116]), ("elong", "Elongation harmonics (116 to 131)", np.r_[116:132]),
         ("kc", "Feature 132 (kc)", np.r_[132:133]), ("lv", "Log normalised variance (133)", np.r_[133:134]),
         ("bright", "Brightness only (134, 136): reference, not given to any new model", np.array(L.BRIGHT))]
KINDS = [("raster", "Raster pairs"), ("same", "Shell-ordered, both frames in one shell"), ("cross", "Shell-ordered, frames in two shells")]


def pairs(v):
    """Neighbouring recorded frames (A, A + one step), presented in a random order. Returns rows and labels."""
    t = env.table(v)
    acq = O.acq_index(v)
    A = t.off[t.recorded & (np.abs(t.off).max(1) <= RAD)]
    out = []
    for ax in range(3):
        B = A + E[ax]
        ok = np.abs(B).max(1) <= RAD
        ok[ok] &= t.recorded[t.rows(B[ok])]
        out.append((A[ok], B[ok], np.full(ok.sum(), ax)))
    A, B, ax = [np.concatenate([o[k] for o in out]) for k in range(3)]
    flip = np.random.default_rng(int(v[-2:])).random(len(A)) < 0.5
    A, B = np.where(flip[:, None], B, A), np.where(flip[:, None], A, B)
    rA, rB = t.rows(A), t.rows(B)
    first_earlier = acq[rA] < acq[rB]
    first_closer = np.abs(A).sum(1) < np.abs(B).sum(1)
    same = np.abs(A).max(1) == np.abs(B).max(1)
    return {"X": (t.F[rA] - t.F[rB]).astype(np.float32), "y": first_earlier, "earlier_closer": first_earlier == first_closer, "same": same,
            "gap": np.abs(acq[rA] - acq[rB]), "ax": ax}


def fit_task(task):
    train, name, tr, va, fk = task
    from sklearn.ensemble import HistGradientBoostingClassifier
    cols = next(f[2] for f in FSETS if f[0] == fk)
    Xs, ys = [], []
    for v in tr:
        p = pairs(v)
        m = np.ones(len(p["y"]), bool) if v in RA else p["same"]
        Xs.append(p["X"][m][:, cols]); ys.append(p["y"][m])
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0, random_state=0).fit(np.vstack(Xs), np.concatenate(ys))
    out = {}
    for v in va:
        p = pairs(v)
        out[v] = (m.predict(p["X"][:, cols]) == p["y"])
    return train, fk, out


def tasks():
    ts = []
    ts.append(("raster", "03-29", [v for v in RA if L.DATE_OF[v] != "03-29"], [v for v in RA if L.DATE_OF[v] == "03-29"]))
    ts.append(("raster", "04-03", [v for v in RA if L.DATE_OF[v] != "04-03"], [v for v in RA if L.DATE_OF[v] == "04-03"]))
    ts.append(("raster", "shell", RA, SH))
    ts.append(("one-shell", "raster", SH, RA))
    for d in sorted({L.DATE_OF[v] for v in SH}):
        ts.append(("one-shell", d, [v for v in SH if L.DATE_OF[v] != d], [v for v in SH if L.DATE_OF[v] == d]))
    return [(tr_name, name, tr, va, fk) for tr_name, name, tr, va in ts for fk, _, _ in FSETS]


def main():
    t0 = time.time()
    T = tasks()
    print(f"[j27] step 1/2: {len(T)} fits, estimate 4 min", flush=True)
    hits = {}                                               # (train, fset) -> {vol: hit array}
    for train, fk, out in L.pmap(fit_task, T, max(1, L.ncpu() - 2), "j27 fits"):
        hits.setdefault((train, fk), {}).update(out)
    print(f"[j27] step 2/2: tables ({time.time() - t0:.0f}s so far)", flush=True)
    P = {v: pairs(v) for v in env.ALL_VOLS}
    kind = {v: (np.full(len(P[v]["y"]), "raster") if v in RA else np.where(P[v]["same"], "same", "cross")) for v in env.ALL_VOLS}

    def acc(train, fk, k, sel=None):
        """Pooled accuracy, and the lowest and highest volume, for test pairs of one kind."""
        per, hs = [], []
        for v in env.ALL_VOLS:
            m = kind[v] == k
            if sel is not None:
                m = m & sel(P[v])
            if m.any():
                h = hits[(train, fk)][v][m]
                hs.append(h); per.append(h.mean())
        if not hs:
            return None
        h = np.concatenate(hs)
        return float(h.mean()), int(len(h)), float(min(per)), float(max(per)), len(per)

    cell = lambda a: "-" if a is None else f"{L.pct(a[0])} ({L.pct(a[2], 0)} to {L.pct(a[3], 0)} over {a[4]} volumes)"
    short = lambda a: "-" if a is None else f"{L.pct(a[0])} ({a[1]:,})"
    js = {}
    rows = []
    for train in ("raster", "one-shell"):
        for fk, fl, _ in FSETS:
            r = [train, fl]
            for k, _ in KINDS:
                a = acc(train, fk, k)
                js[f"{train}|{fk}|{k}"] = a
                r.append(cell(a))
            rows.append(r)
    body = ("**Question.** Can the order in which two neighbouring frames were recorded be read from the feature differences the stencil and ranker are given? "
            "A model sees first-frame minus second-frame features (the pair is presented in a random order) and predicts whether the first was recorded earlier. 50% is chance. "
            f"Frames within {RAD} steps of the optimum on every knob; a volume is never scored by a model that trained on its day. "
            "Training sets are built so that \"earlier\" cannot be learned as \"closer\": raster pairs, or shell-ordered pairs with both frames in one shell.\n\n"
            "**Accuracy at saying which frame was recorded first** (pooled, with the lowest and highest volume):\n\n")
    body += L.md_table(["Trained on", "Features"] + [kl for _, kl in KINDS], rows)
    body += "\n**All 134 differences, split by whether the earlier frame is the closer one, and by how many frames apart the two were recorded** (accuracy, pairs):\n\n"
    rows = []
    for train in ("raster", "one-shell"):
        for k, kl in KINDS:
            r = [train, kl, short(acc(train, "all", k, lambda p: p["earlier_closer"])), short(acc(train, "all", k, lambda p: ~p["earlier_closer"]))]
            for lo, hi in ((1, 1), (2, 10), (11, 10 ** 9)):
                r.append(short(acc(train, "all", k, lambda p, lo=lo, hi=hi: (p["gap"] >= lo) & (p["gap"] <= hi))))
            for ax in range(3):
                r.append(short(acc(train, "all", k, lambda p, ax=ax: p["ax"] == ax)))
            rows.append(r)
    body += L.md_table(["Trained on", "Test pairs", "Earlier frame is closer", "Earlier frame is further", "Recorded 1 frame apart", "2 to 10 apart", "More than 10 apart",
                        "Focus pairs", "Stigmator x pairs", "Stigmator y pairs"], rows)
    body += ("\n**How to read it.** A row well above 50% means the feature group carries recording time. The column for frames in two shells is the stencil's situation: "
             "a model that learned only \"which was recorded first\", from data where that says nothing about distance, also picks out the closer frame there.\n")
    L.save_json(JOB, "summary.json", js)
    L.write_section(JOB, 1, "Can recording order be read from the difference features? (J27)", body)
    print("\n" + body)
    print(f"[j27] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
