"""XGBoost against scikit-learn's HistGradientBoosting for the AFAS stage-1 jump, recorded images only.

Rules (user, 2026-12-16): nothing outside the recorded lattice is ever used, no start on an edge, nothing learned from
samples recorded on the same day as the test sample ("days held out"), scored on the fixed no-edge starts.

* Probes: one step each way on each knob (six probes). From a start that is off every edge these are always recorded images.
* Training starts: every start off all edges of every training sample (every lattice point with |offset| <= half-1).
* Inputs: probe minus start differences of the spectrum features 0..133 (the collaborator's clean set).
  "bright" adds the differences of features 134 (mean brightness) and 136 (total power) for every probe.
* Targets: the start's offset from the best setting on each knob; one regressor per knob, same settings for both libraries.

    python local/xgb_vs_hgb.py            # run every split, resumable; saves outputs/xgboost_test/preds_<split>.npz
"""
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "6"
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "local/sem-afas-review"), str(REPO / "local/sem-afas-review/night")]
import numpy as np
import nlib as L
from nlib import env
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor

OUT = REPO / "outputs/xgboost_test"
P1 = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
FEAT = {"clean": np.arange(134), "bright": np.r_[np.arange(134), 134, 136]}


def inner_starts():
    out = {}
    for r in csv.DictReader(open(REPO / "outputs/fixed_starts_inner.csv")):
        h = env.table(r["volume_id"]).half
        out.setdefault(r["volume_id"], []).append((int(r["iz"]) - h[0], int(r["ix"]) - h[1], int(r["iy"]) - h[2]))
    return {v: np.array(s) for v, s in out.items()}


def build(vols, starts=None):
    """Rows for the given samples. starts: {sample: (n,3) offsets} or None for every start off all edges."""
    X, Y, V, S = [], [], [], []
    for v in vols:
        t = env.table(v)
        half = np.array(t.half)
        s = t.starts() if starts is None else starts[v]
        if starts is None:
            s = s[(np.abs(s) <= half - 1).all(1)]                         # off every edge
        assert (np.abs(s[:, None, :] + P1[None]) <= half).all(), "a probe would leave the recorded lattice"
        rows0 = t.rows(s)
        rows = np.stack([t.rows(s + p) for p in P1], 1)
        assert t.recorded[rows0].all() and t.recorded[rows].all()
        F0 = t.F[rows0].astype(np.float32)
        D = np.stack([t.F[rows[:, k]].astype(np.float32) - F0 for k in range(6)], 1)   # (n, 6, 137)
        X.append(D); Y.append(s.astype(np.float32)); V += [v] * len(s); S.append(s)
    return np.concatenate(X), np.vstack(Y), np.array(V), np.vstack(S)


def flat(D, kind):
    return D[:, :, FEAT[kind]].reshape(len(D), -1)


def fit_hgb(X, Y):
    return [HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0, random_state=0).fit(X, Y[:, a]) for a in range(3)]


def fit_xgb(X, Y):
    return [xgb.XGBRegressor(n_estimators=200, learning_rate=0.1, max_leaves=31, max_depth=0, grow_policy="lossguide", tree_method="hist",
                             reg_lambda=1.0, n_jobs=6, random_state=0).fit(X, Y[:, a]) for a in range(3)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    test_starts = inner_starts()
    log = OUT / "run.log"

    def say(msg):
        print(msg, flush=True)
        with log.open("a") as f:
            f.write(msg + "\n")

    for name, train, val in L.splits("lso"):
        f = OUT / f"preds_{name}.npz"
        if f.exists():
            say(f"{name}: already done")
            continue
        t0 = time.time()
        Dtr, Ytr, _, _ = build(train)
        Dte, Yte, Vte, Ste = build(val, {v: test_starts[v] for v in val})
        say(f"{name}: train {len(Ytr)} starts from {len(train)} samples, test {len(Yte)} starts from {len(val)} samples")
        res = {"vols": Vte, "starts": Ste}
        for kind in ("clean", "bright"):
            Xtr, Xte = flat(Dtr, kind), flat(Dte, kind)
            for lib, fit in (("hgb", fit_hgb), ("xgb", fit_xgb)):
                t1 = time.time()
                ms = fit(Xtr, Ytr)
                res[f"{lib}|{kind}"] = np.stack([m.predict(Xte) for m in ms], 1)
                e = np.abs(np.rint(res[f"{lib}|{kind}"]) - Yte)
                say(f"  {lib:3s} {kind:6s} inputs {Xtr.shape[1]} | exact {100*(e.max(1)==0).mean():.1f}% within1 {100*(e.max(1)<=1).mean():.1f}% | {time.time()-t1:.0f}s")
        np.savez_compressed(f, **res)
        say(f"{name}: done in {time.time()-t0:.0f}s")
    say("all splits done")


if __name__ == "__main__":
    main()
