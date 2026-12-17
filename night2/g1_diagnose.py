"""G1: why last night's pixel ranker (night/g01_pixrank.py) fails on vol_10, vol_38 (and vol_24, vol_36).

    python night2/g1_diagnose.py          (from probe-jump/, about 2-4 min on 2 threads; reads frames_u8.npy for image stats)

Reads only saved tables (nothing is trained):
    night/out/g01_pixrank/crit_<split>_<vol>.npz   pixel ranker, key pp_cnn (rows, 3 knobs, 2 signs) = P(neighbour closer)
    finish/dump/<vol>.npz                          feature ranker P (rows, 6), cv5 models (v3_clean)
    night/cache/frames_u8.npy + frames_index.npz   raw frames (image statistics only)
Writes night2/out/g1/g1.log (stdout) and g1.json.  section.md is written by hand from the log.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import env

OUT = ROOT / "night2" / "out" / "g1"
OUT.mkdir(parents=True, exist_ok=True)
CRIT = ROOT / "night" / "out" / "g01_pixrank"
DUMP = ROOT / "finish" / "dump"
E = np.eye(3, dtype=int)
DIRS = np.array([sg * E[ax] for ax in range(3) for sg in (1, -1)])
DN = ["z+", "z-", "x+", "x-", "y+", "y-"]
LV = 133
BAD = ["vol_10", "vol_38", "vol_24", "vol_36"]
GOOD = ["vol_05", "vol_19", "vol_33"]
G2 = np.array([[a, b, c] for a in range(-2, 3) for b in range(-2, 3) for c in range(-2, 3)])
T0 = time.time()
ALL = [f"vol_{i:02d}" for i in range(1, 41)]


def say(m, done=None, total=None):
    el = time.time() - T0
    tail = f", ~{el / done * (total - done):.0f}s left" if done else ""
    print(f"[g1 {el:5.0f}s{tail}] {m}", flush=True)


def cv5_split(v):
    for f in range(5):
        if v in env.FOLDS[f]["val"]:
            return f"cv5_f{f}"


def pix_table(split, v):
    f = CRIT / f"crit_{split}_{v}.npz"
    if not f.exists():
        return None
    return np.load(f)["pp_cnn"].reshape(-1, 6)


def pair_set(t):
    """Every (B within Chebyshev 2 of the optimum, single-knob neighbour N): rows, direction, truth, L1 of B."""
    rb = t.rows(G2)
    R, D, Y, L1 = [], [], [], []
    for d in range(6):
        rn = t.rows(G2 + DIRS[d])
        ok = (rb >= 0) & (rn >= 0)
        ok[ok] &= t.recorded[rb[ok]] & t.recorded[rn[ok]]
        y = np.abs(G2 + DIRS[d]).sum(1) < np.abs(G2).sum(1)
        R.append(rb[ok]); D.append(np.full(ok.sum(), d)); Y.append(y[ok]); L1.append(np.abs(G2[ok]).sum(1))
    return np.concatenate(R), np.concatenate(D), np.concatenate(Y), np.concatenate(L1)


def analyse(v, split, P, Fr, out):
    t = env.table(v)
    lv = t.F[:, LV]
    r0 = t.rows(np.zeros((1, 3), int))[0]
    rn = t.rows(DIRS)
    res = {}
    for nm, T in (("pix", P), ("feat", Fr)):
        if T is None:
            continue
        p_out = T[r0]                                            # P(neighbour d closer than optimum): want < 0.2
        p_in = np.array([T[rn[d], d ^ 1] for d in range(6)])      # from neighbour d, P(optimum closer): want > 0.2 (and > 0.5)
        R, D, Y, L1 = pair_set(t)
        p = T[R, D]
        ok = np.isfinite(p)
        wrong = (p > 0.5) != Y
        conf = wrong & (np.abs(p - 0.5) > 0.4)
        # decisions the finish makes with "sharper AND rating > 0.2"
        sh = lv[t.rows(t.off[R] + DIRS[D])] > lv[R]
        leave_opt = int(((p_out > 0.2) & (lv[rn] > lv[r0])).sum())
        one = (L1 == 1)
        refuse = one & Y & ~(p > 0.2)                             # one step off, move to the optimum rated <= 0.2
        res[nm] = dict(p_out=p_out.round(3).tolist(), p_in=p_in.round(3).tolist(),
                       acc2=float((~wrong[ok]).mean()), conf_wrong=float(conf[ok].mean()),
                       acc_by_knob=[float((~wrong[ok & (D // 2 == a)]).mean()) for a in range(3)],
                       acc_by_l1=[float((~wrong[ok & (L1 == k)]).mean()) if (ok & (L1 == k)).any() else None for k in range(5)],
                       conf_by_knob=[float(conf[ok & (D // 2 == a)].mean()) for a in range(3)],
                       wrong_dirs=[int((wrong & ok & (D == d)).sum()) for d in range(6)],
                       mean_p_true=float(p[ok & Y].mean()), mean_p_false=float(p[ok & ~Y].mean()),
                       leave_opt=leave_opt, refuse_1=int(refuse.sum()), n_1=int((one & Y).sum()),
                       # "toward": among one-step rows, the rating of the move toward the optimum
                       toward_1=[float(T[t.rows([-DIRS[d]])[0], d]) for d in range(6)])
    res["sharp"] = dict(opt_minus_nbr=(lv[r0] - lv[rn]).round(3).tolist(),
                        acc2=float(((lv[t.rows(t.off[R] + DIRS[D])] > lv[R]) == Y).mean()))
    out[f"{split}|{v}"] = res
    return res


def fmt(a):
    return " ".join(f"{x:4.2f}" for x in a)


def image_stats(vols):
    fr = np.load(ROOT / "night" / "cache" / "frames_u8.npy", mmap_mode="r")
    ix = dict(np.load(ROOT / "night" / "cache" / "frames_index.npz"))
    S = {}
    for k, v in enumerate(vols):
        t = env.table(v)
        m = ix[f"map_{v}"]
        r0 = t.rows(np.zeros((1, 3), int))[0]
        im = fr[m[r0]].astype(np.float64)
        c = im[66:322, 66:322]
        # noise proxy: std of the difference of the optimum with its 1-pixel shift, relative to the image std
        hp = np.diff(im, axis=1).std() / im.std()
        rn = t.rows(DIRS)
        # how different the neighbours look from the optimum after per-image standardisation (what the network sees)
        z = lambda x: (x - x.mean()) / (x.std() + 1e-3)
        dif = [float(np.abs(z(fr[m[r]][66:322, 66:322].astype(float)) - z(c)).mean()) for r in rn]
        S[v] = dict(mean=float(im.mean()), std=float(im.std()), cv=float(im.std() / im.mean()), cv_centre=float(c.std() / c.mean()),
                    sat=float(((im <= 1) | (im >= 254)).mean()), hp=float(hp), nbr_diff=[round(x, 3) for x in dif],
                    mag=float(t.mag), dac=t.dac.tolist(), half=list(t.half),
                    dlv_step=[float(t.F[r0, LV] - (t.F[rn[2 * a], LV] + t.F[rn[2 * a + 1], LV]) / 2) for a in range(3)])
        if (k + 1) % 5 == 0:
            say(f"image statistics {k + 1}/{len(vols)}", k + 1, len(vols))
    return S


def main():
    out = {}
    vols = BAD + GOOD
    say("part 1: cv5 pixel tables vs cv5 feature ranker, at and next to the optimum")
    for i, v in enumerate(vols):
        sp = cv5_split(v)
        P = pix_table(sp, v)
        Fr = np.load(DUMP / f"{v}.npz")["P"] if (DUMP / f"{v}.npz").exists() else None
        r = analyse(v, sp, P, Fr, out)
        say(f"{v} ({sp}) done", i + 1, len(vols))
        for nm in ("pix", "feat"):
            if nm not in r:
                continue
            q = r[nm]
            print(f"    {nm:4s} at optimum P(nbr closer) {DN}: {fmt(q['p_out'])}   leave-opt decisions (sharper & >0.2): {q['leave_opt']}")
            print(f"    {nm:4s} from nbr, P(opt closer):          {fmt(q['p_in'])}   one step off, move to opt rated <=0.2: {q['refuse_1']}/{q['n_1']}")
            print(f"    {nm:4s} pairs within 2: acc {q['acc2']:.3f}, confident wrong {q['conf_wrong']:.3f}; acc by knob z/x/y {fmt(q['acc_by_knob'])}; "
                  f"conf wrong by knob {fmt(q['conf_by_knob'])}; acc by L1 of B {q['acc_by_l1']}; wrong per dir {q['wrong_dirs']}; "
                  f"mean P on true {q['mean_p_true']:.2f}, on false {q['mean_p_false']:.2f}")
        print(f"    sharpness opt minus nbr {fmt(r['sharp']['opt_minus_nbr'])}; pairs within 2 acc {r['sharp']['acc2']:.3f}")
    say("part 2: other splits of the same volumes (lso, xp_raster, ob) where saved")
    for v in vols:
        for sp in ("lso_" + env_day(v), "xp_raster", "ob_" + cv5_split(v), "ob_lso_" + env_day(v)):
            P = pix_table(sp, v)
            if P is None:
                continue
            r = analyse(v, sp, P, None, out)["pix"]
            print(f"  {v} {sp:14s} at opt {fmt(r['p_out'])} | from nbr {fmt(r['p_in'])} | acc2 {r['acc2']:.3f} conf wrong {r['conf_wrong']:.3f} "
                  f"knob {fmt(r['acc_by_knob'])} | leave-opt {r['leave_opt']} refuse {r['refuse_1']}/{r['n_1']}")
    say("part 3: all 40 volumes, cv5 pixel table: leave-opt decisions and accuracy within 2 (to see if the 4 are outliers)")
    rows = []
    for v in ALL:
        P = pix_table(cv5_split(v), v)
        Fr = np.load(DUMP / f"{v}.npz")["P"] if (DUMP / f"{v}.npz").exists() else None
        r = analyse(v, cv5_split(v), P, Fr, out)
        rows.append((v, r))
    say("part 4: image statistics of the optimum frame, all 40 volumes")
    S = image_stats(ALL)
    out["img"] = S
    print("  vol     pix acc2 conf  leave refuse | feat acc2 leave refuse | mag      dac           half      cv    cv_ctr  hp    sat   dlv/step z,x,y      nbr diff (z+ z- x+ x- y+ y-)")
    for v, r in rows:
        s = S[v]
        p, f = r["pix"], r.get("feat", {})
        print(f"  {v}  {p['acc2']:.3f} {p['conf_wrong']:.3f}  {p['leave_opt']}    {p['refuse_1']}/{p['n_1']}  |  {f.get('acc2', float('nan')):.3f}  {f.get('leave_opt', -1)}  "
              f"{f.get('refuse_1', -1)}/{f.get('n_1', -1)}   | {s['mag']:8.0f} {str([round(d) for d in s['dac']]):14s} {str(s['half']):10s} {s['cv']:.3f} {s['cv_centre']:.3f} "
              f"{s['hp']:.3f} {s['sat']:.3f} {fmt(s['dlv_step'])}   {fmt(s['nbr_diff'])}" + ("   <-- failing" if v in BAD else ""))
    say("part 5: per split family, outward volumes whose optimum the network rates worse than a neighbour (p_out > 0.5)")
    fam = {"cv5": lambda v: cv5_split(v), "lso": lambda v: "lso_" + env_day(v), "xp_raster": lambda v: "xp_raster"}
    for fn, f in fam.items():
        bad_o, bad_r, tot, ref, n1, wk = [], [], 0, 0, 0, np.zeros(3)
        for v in ALL:
            P = pix_table(f(v), v)
            if P is None or int(v[-2:]) < 14:
                continue
            r = analyse(v, f(v), P, None, {})["pix"]
            tot += 1
            po = np.array(r["p_out"])
            if (po > 0.5).any():
                bad_o.append(f"{v[-2:]}:{''.join(DN[d] for d in np.flatnonzero(po > 0.5))}")
                wk += [(po[2 * a:2 * a + 2] > 0.5).any() for a in range(3)]
            ref += r["refuse_1"]; n1 += r["n_1"]
        print(f"  {fn:10s} {tot} outward volumes; optimum rated worse than a neighbour in {len(bad_o)}: {' '.join(bad_o)}; "
              f"by knob z/x/y {wk.astype(int).tolist()}; one step off, move to opt rated <= 0.2: {ref}/{n1}")
    (OUT / "g1.json").write_text(json.dumps(out, indent=1))
    say("done")


def env_day(v):
    k = int(v[-2:])
    for d, r in {"03-29": range(1, 8), "04-03": range(8, 14), "08-24": range(14, 16), "08-27": range(16, 18),
                 "10-08": range(18, 25), "10-29": range(25, 32), "10-31": range(32, 41)}.items():
        if k in r:
            return d


if __name__ == "__main__":
    main()
