"""Focus-pair check: do the images at focus+1 and focus-1 say which stigmator is off, so the stigmator checks can be skipped?

    python finish/fc05_focuspair.py        (about 1-2 min; needs finish/dump from fc01)

Optics: the stretched part of the blur is 2*z*(a, b), so the focus+1 and focus-1 images are stretched in opposite
directions by an amount proportional to the stigmator error.  Signal = difference of the 16 "ellipse" features
(feat.py columns 116..131) between the two images.  A LINEAR map (16 numbers -> stig x error, stig y error) is fitted on
the training volumes of each fold, on positions within 2 steps of their optimum; nothing else is learned.

Part A measures the signal on the real held-out landings.  Part B runs a finish that uses it:
    1. image focus+1 and focus-1 of the current best B; move by v3_clean's rule (sharper AND ranker > 0.2);
    2. once B beats both, predict the stigmator error from the pair; for each stigmator with |prediction| >= theta,
       image only the neighbour on the predicted side; move by the same rule and go back to 1;
    3. stop when nothing moves.  theta = 0 checks one side of each stigmator; large theta never checks stigmators.
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "v3_clean"))
import env
import ctrl as C
from fc02_skip import DUMP, OUT, DIRS, G5

HARM, LV = slice(116, 132), 133
THETAS = [0.0, 0.15, 0.25, 0.35, 0.5, 0.75, 99.0]
ZP, ZM = DIRS[0], DIRS[1]


def pair_signal(t, pos):
    """Ellipse(focus+1) - ellipse(focus-1) at each position (n,16); NaN rows where a neighbour is outside the area."""
    rp, rm = t.rows(pos + ZP), t.rows(pos + ZM)
    ok = (rp >= 0) & (rm >= 0)
    out = np.full((len(pos), 16), np.nan)
    out[ok] = t.F[rp[ok], HARM] - t.F[rm[ok], HARM]
    return out


def fit_linear(train_vols, ridge=1e-3):
    X, Y = [], []
    for v in train_vols:
        t = env.table(v)
        x = pair_signal(t, G5)
        ok = ~np.isnan(x).any(1)
        X.append(x[ok]); Y.append(-G5[ok][:, 1:3])               # stigmator error = optimum - position
    X, Y = np.vstack(X), np.vstack(Y).astype(float)
    X1 = np.hstack([X, np.ones((len(X), 1))])
    return np.linalg.solve(X1.T @ X1 + ridge * np.eye(17), X1.T @ Y)          # (17, 2)


class Stop(Exception):
    pass


def run_pair(t, s, u, P, W, theta, max_steps=50):
    F, lv = t.F, t.F[:, LV]
    row = lambda p: t.rows([p])[0]
    ok = np.zeros(len(s), int); n = np.zeros(len(s), int)
    for i in range(len(s)):
        st = s[i]
        seen = {tuple(st)} | {tuple(st + p) for p in C.CROSS}
        b = tuple(st - np.rint(u[i]).astype(int))
        k = 7 + (b not in seen)
        seen.add(b)
        if not t.in_area([b])[0]:
            n[i] = k; continue
        here, rej, dead = b, set(), False

        def look(p):
            nonlocal k, here
            if p not in seen:
                if max_steps - k <= 1:
                    raise Stop
                k += 1; seen.add(p); here = p
                if not t.in_area([p])[0]:
                    raise KeyError
        try:
            while True:
                moved = False
                for d in (0, 1):                                   # the focus pair
                    p = tuple(np.array(b) + DIRS[d])
                    if p in rej:
                        continue
                    look(p)
                    if lv[row(p)] > lv[row(b)] and P[row(b), d] > C.PTHR:
                        rej.add(b); b = p; moved = True; break
                    rej.add(p)
                if moved:
                    continue
                x = pair_signal(t, np.array([b]))[0]
                zp, zm = tuple(np.array(b) + ZP), tuple(np.array(b) + ZM)
                if np.isnan(x).any() or zp not in seen or zm not in seen:
                    pr, th = np.array([1.0, 1.0]), -1.0            # no pair available: check stigmators blind
                else:
                    pr, th = np.r_[x, 1.0] @ W, theta
                for j in np.argsort(-np.abs(pr)):
                    if abs(pr[j]) < th:
                        continue
                    sides = [0 if pr[j] > 0 else 1] if th >= 0 else [0, 1]
                    for sd in sides:
                        d = 2 * (j + 1) + sd
                        p = tuple(np.array(b) + DIRS[d])
                        if p in rej:
                            continue
                        look(p)
                        if lv[row(p)] > lv[row(b)] and P[row(b), d] > C.PTHR:
                            rej.add(b); b = p; moved = True; break
                        rej.add(p)
                    if moved:
                        break
                if not moved:
                    break
        except Stop:
            pass
        except KeyError:
            dead = True
        if not dead:
            k += here != b
            ok[i] = int(b == (0, 0, 0))
        n[i] = k
    return ok, n


def main():
    t0 = time.time()
    A = {k: [] for k in ("pred", "err", "grp", "ez")}
    R = {th: {} for th in THETAS}
    nv = 0
    for f in range(5):
        W = fit_linear(list(env.FOLDS[f]["train"]))
        for vid in env.FOLDS[f]["val"]:
            t = env.table(vid); z = np.load(DUMP / f"{vid}.npz")
            s, u, P = z["s"], z["u"], z["P"]
            land = s - np.rint(u).astype(int)
            x = pair_signal(t, land)
            good = ~np.isnan(x).any(1)
            A["pred"].append(np.hstack([x[good], np.ones((int(good.sum()), 1))]) @ W); A["err"].append(-land[good][:, 1:3])
            A["ez"].append(-land[good][:, 0]); A["grp"].append(np.full(int(good.sum()), int(vid[-2:]) <= 13))
            for th in THETAS:
                R[th][vid] = run_pair(t, s, u, P, W, th)
            nv += 1
            el = time.time() - t0
            print(f"  {vid}: theta 0 {100 * R[0.0][vid][0].mean():5.1f}% / {R[0.0][vid][1].mean():5.2f}   theta 0.35 {100 * R[0.35][vid][0].mean():5.1f}% / "
                  f"{R[0.35][vid][1].mean():5.2f}   [{nv}/40 volumes, {el:.0f}s elapsed, ~{el / nv * (40 - nv):.0f}s left]", flush=True)

    pred, err, grp, ez = np.vstack(A["pred"]), np.vstack(A["err"]), np.concatenate(A["grp"]), np.concatenate(A["ez"])
    print("\nA. THE SIGNAL, measured at the real landings of held-out volumes (linear map from 16 ellipse differences)")
    for nm, m in (("vol 01-13 (raster)", grp), ("vol 14-40 (outward)", ~grp), ("all 40", np.ones(len(grp), bool))):
        print(f"   {nm}  (n={int(m.sum())})")
        for j, kn in enumerate(("stig x", "stig y")):
            e, p = err[m, j], pred[m, j]
            off = e != 0
            print(f"     {kn}: correlation with the true error {np.corrcoef(p, np.clip(e, -2, 2))[0, 1]:+.2f}   "
                  f"right side when the knob is off: {100 * (np.sign(p[off]) == np.sign(e[off])).mean():.1f}%   "
                  f"mean |prediction| when off {np.abs(p[off]).mean():.2f}, when right {np.abs(p[~off]).mean():.2f}")
        for th in (0.15, 0.25, 0.35, 0.5):
            e, p = err[m], pred[m]
            skip = np.abs(p) < th
            print(f"     theta {th:.2f}: skips the knob in {100 * skip[e == 0].mean():5.1f}% of cases where it is right, and wrongly in {100 * skip[e != 0].mean():5.1f}% of cases where it is off")
    print("   does it still work when focus itself is off at the landing?  right-side rate for stig x: " +
          "  ".join(f"focus error {k:+d}: {100 * (np.sign(pred[(ez == k) & (err[:, 0] != 0), 0]) == np.sign(err[(ez == k) & (err[:, 0] != 0), 0])).mean():.0f}%" for k in (-1, 0, 1)))

    ref = np.load(OUT / "v3_ref.npz")
    G = {"vol 01-13 (raster)": [v for v in env.ALL_VOLS if int(v[-2:]) <= 13], "vol 14-40 (outward)": [v for v in env.ALL_VOLS if int(v[-2:]) >= 14], "all 40": env.ALL_VOLS}
    print("\nB. FINISH USING THE FOCUS PAIR, exact success / mean images, every start")
    print(f"   {'method':22s}   " + "   ".join(f"{g:>20s}" for g in G))
    rows = [("v3_clean", {v: (ref[v + "|ok"], ref[v + "|n"]) for v in env.ALL_VOLS})] + \
           [(f"pair, theta {th:.2f}" if th < 9 else "pair, never check stig", R[th]) for th in THETAS]
    for nm, V in rows:
        print(f"   {nm:22s}   " + "   ".join(f"{100 * np.concatenate([V[v][0] for v in vs]).mean():5.1f}% / {np.concatenate([V[v][1] for v in vs]).mean():5.2f}".rjust(20) for vs in G.values()))
    base = rows[0][1]
    for th in (0.0, 0.35):
        lose = [f"{v[-2:]}:{100 * (R[th][v][0].mean() - base[v][0].mean()):+.0f}" for v in env.ALL_VOLS if abs(R[th][v][0].mean() - base[v][0].mean()) > 0.03]
        print(f"   theta {th:.2f}, volumes that change by more than 3 points against v3_clean: {' '.join(lose) or '-'}")
    np.savez(OUT / "fc05.npz", **{f"{v}|{th}|{w}": R[th][v][j] for th in THETAS for v in env.ALL_VOLS for j, w in enumerate(("ok", "n"))})
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
