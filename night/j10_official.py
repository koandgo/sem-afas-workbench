"""J10 official-simulator check.  Runs two clean controllers LIVE (real models called per step, no memoised tables):
  (1) through the repo's table evaluator on every start  -> must equal the fast replay used all night;
  (2) through the real SEM-FASTGym simulator on real images (20 starts per held-out volume, folds 0 and 3)
      -> must equal the table evaluator on the same episodes."""
import sys
import joblib
import numpy as np
import nlib as L
from nlib import env

JOB = "j10_official"
CFGS = {"Sharper only, full ring": {"fin": "ring", "crit": "lv", "pair": None},
        "Sharper only + best 2 two-knob diagonals": {"fin": "ring", "crit": "lv", "pair": None, "diag": 2, "diag_k": 2}}
PAT = L.PATTERNS["cross2"]


class Grow:
    def __init__(self):
        self.v = []

    def __getitem__(self, i):
        return self.v[i]


class Live:
    """Adapter so nlib.ring drives a real episode object (TableEp or OfficialEp). Positions are relative to the start."""

    def __init__(self, ep):
        self.ep, self.lv = ep, Grow()
        self.V = type("V", (), {})()
        self.V.crit, self.V.aux = {"lv": self.lv}, {}
        self.imgs, self.feats, self.abs = {}, {}, (0, 0, 0)
        self._add((0, 0, 0), ep.feat)
        self.outcome = None

    def _add(self, p, f):
        self.imgs[p] = len(self.lv.v); self.lv.v.append(float(f[L.LV])); self.feats[p] = f

    @property
    def left(self):
        return self.ep.steps_remaining

    @property
    def steps(self):
        return self.ep.steps

    def move(self, p):
        try:
            f = self.ep.move_to(*p)
        except env.Done:
            raise L.Done
        self.abs = p
        self._add(p, f)
        return self.imgs[p]

    def look(self, p):
        return self.imgs[p] if p in self.imgs else self.move(p)

    def stop(self):
        self.ep.stop()


def make(cfg):
    def make_controller(train_vols):
        tr = sorted(train_vols)
        ms = [joblib.load(L.CACHE / f"s1_cross2_clean_{L._key(tr, 200, False)}_{ax}.joblib") for ax in range(3)]

        def ctrl(ep):
            lv = Live(ep)
            try:
                for p in PAT:
                    lv.move(tuple(int(c) for c in p))
                f0 = lv.feats[(0, 0, 0)]
                X = np.hstack([f0[L.F0["clean"]]] + [lv.feats[tuple(int(c) for c in p)][L.DIFF] - f0[L.DIFF] for p in PAT]).astype(np.float32)[None]
                u = np.array([m.predict(X)[0] for m in ms])
                c = tuple(int(q) for q in -np.rint(u))
                lv.look(c)
                L.ring(lv, c, (-u) - np.array(c), cfg)
            except L.Done:
                return
        return ctrl
    return make_controller


def main():
    L.s1_run("cv5", ["cross2"], ["clean"])
    rep = L.replay([(n, "cv5", "cross2", "clean", "", "clean", c, 50) for n, c in CFGS.items()], tag="replay")
    rows, ok_all = [], True
    for n, c in CFGS.items():
        print(f"[live table] {n}", flush=True)
        s = env.evaluate(make(c), folds=(0, 1, 2, 3, 4), verbose=True)
        S = L.summ(rep[n])
        d = max(abs(s["per_volume"][v]["exact_success"] - S["per_volume"][v]) for v in env.ALL_VOLS)
        di = max(abs(s["per_volume"][v]["mean_steps"] - S["img_per_vol"][v]) for v in env.ALL_VOLS)
        ok = d < 1e-9 and di < 1e-9
        ok_all &= ok
        rows.append([n, "live models, table evaluator, all starts vs fast replay", L.pct(s["exact_success"], 2), f"{s['mean_steps']:.3f}", L.pct(S["exact"], 2), f"{S['images']:.3f}", "identical" if ok else f"DIFFERENT (max per-volume gap {d:.3g})"])
        print(rows[-1], flush=True)
        for fold in (0, 3):
            t = env.evaluate(make(c), folds=(fold,), max_starts=20, verbose=False)
            print(f"[official] {n} fold {fold} (about 2 min, no progress output from the harness)", flush=True)
            o = env.evaluate_official(make(c), fold=fold, max_starts=20)
            oe, os_ = o.get("exact_success", o.get("success_rate")), o.get("mean_steps")
            same = abs(oe - t["exact_success"]) < 1e-9 and abs(os_ - t["mean_steps"]) < 1e-9
            ok_all &= same
            rows.append([n, f"official simulator vs table evaluator, fold {fold}, 20 starts per volume (160 episodes)", L.pct(oe, 2), f"{os_:.3f}", L.pct(t["exact_success"], 2), f"{t['mean_steps']:.3f}", "identical" if same else "DIFFERENT"])
            print(rows[-1], flush=True)
    body = "Every number in this report comes from a fast replay that looks up precomputed model outputs. This job checks that shortcut twice for two of the new clean finishers: against the repo's own evaluator with live models, and against the real simulator on real images.\n\n"
    body += L.md_table(["Controller", "Comparison", "Exact success (first)", "Mean images (first)", "Exact success (second)", "Mean images (second)", "Verdict"], rows)
    body += "\n" + ("**All checks identical.**" if ok_all else "**At least one check differs: treat the affected rows with caution.**") + " Not checked on the real simulator: the one-sided ring and the learned ranker (their models are stored as tables only).\n"
    L.write_section(JOB, 5, "Official-simulator check of the new finishers (J10)", body)
    L.save_json(JOB, "summary.json", {"rows": rows, "ok": bool(ok_all)})
    if not ok_all:
        sys.exit(1)


if __name__ == "__main__":
    main()
