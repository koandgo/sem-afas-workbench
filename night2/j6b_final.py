"""J6b: final table from saved episode arrays (no training, no simulation). One thread.

Prints every table used in night2/RESULTS.md. Scoring days are opened here, once.
Run from probe-jump/:  python night2/j6b_final.py
"""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

T0 = time.time()
STEPS = 9
_step = [0]


def prog(msg):
    _step[0] += 1
    el = time.time() - T0
    left = el / _step[0] * (STEPS - _step[0])
    print(f"[{_step[0]}/{STEPS}] {msg}  (elapsed {el:.1f}s, about {left:.0f}s left)", flush=True)


O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
VOLS = [f"vol_{i:02d}" for i in range(1, 41)]
DAY = {}
for d, r in [("03-29", range(1, 8)), ("04-03", range(8, 14)), ("08-24", (14, 15)), ("08-27", (16, 17)),
             ("10-08", range(18, 25)), ("10-29", range(25, 32)), ("10-31", range(32, 41))]:
    for i in r:
        DAY[f"vol_{i:02d}"] = d
CHOOSE = ["03-29", "08-24", "10-08", "10-31"]
SCORE = ["04-03", "08-27", "10-29"]
BUD = [10, 12, 15, 20, 25]


def load(path, key, budgets=True):
    """r2o files that hold only vol_14-40 take vol_01-13 from the same job's cv5 file (J1's convention)."""
    z = np.load(os.path.join(O, path))
    zc = []

    def get(k, v):
        kk = f"{k}|{v}"
        if kk in z.files:
            return z[kk]
        if not zc:
            zc.append(np.load(os.path.join(O, path.replace("r2o", "cv5"))))
        return zc[0][kk]
    R = {"50": {v: get(f"{key}|50", v) for v in VOLS}}
    if budgets:
        for b in BUD:
            R[str(b)] = {v: get(f"{key}|{b}", v) for v in VOLS}
    return R


def load_g3_hybrid(key):
    R = {"50": {}}
    for d in DAY.values():
        z = np.load(os.path.join(O, "g3", "hybrid", f"lso_{d}.npz"))
        for v in VOLS:
            if DAY[v] == d:
                R["50"][v] = z[f"{key}|50|{v}"]
    return R


def stats(R, vols=VOLS):
    A = np.vstack([R["50"][v] for v in vols])
    out = {"n": len(A), "exact": 100 * A[:, 0].mean(), "img": A[:, 1].mean(), "p90": np.percentile(A[:, 1], 90)}
    if A.shape[1] >= 5:
        off = np.abs(A[:, 2:5]).max(1)
        out["w1"] = 100 * (off <= 1).mean()
        out["w2"] = 100 * (off <= 2).mean()
    for b in BUD:
        if str(b) in R:
            out[f"@{b}"] = 100 * np.concatenate([R[str(b)][v][:, 0] for v in vols]).mean()
    return out


def boot(Ra, Rb, vols, n=2000, seed=0):
    """Paired difference a - b, episode-weighted, 95% interval from resampling volumes (as night/nlib.boot_diff)."""
    na = np.array([len(Ra["50"][v]) for v in vols], float)
    da = np.array([Ra["50"][v][:, 0].sum() - Rb["50"][v][:, 0].sum() for v in vols], float)
    di = np.array([Ra["50"][v][:, 1].sum() - Rb["50"][v][:, 1].sum() for v in vols], float)
    idx = np.random.default_rng(seed).integers(0, len(vols), (n, len(vols)))
    be = 100 * da[idx].sum(1) / na[idx].sum(1)
    bi = di[idx].sum(1) / na[idx].sum(1)
    return (100 * da.sum() / na.sum(), *np.percentile(be, [2.5, 97.5]), di.sum() / na.sum(), *np.percentile(bi, [2.5, 97.5]))


def same(Ra, Rb):
    return all(np.array_equal(Ra["50"][v][:, :2], Rb["50"][v][:, :2]) for v in VOLS)


def worst(Ra, Rb, k=3):
    d = sorted((100 * (Ra["50"][v][:, 0].mean() - Rb["50"][v][:, 0].mean()), v) for v in VOLS)
    return ", ".join(f"{v[4:]}{'*' if DAY[v] in SCORE else ''} {x:+.1f}" for x, v in d[:k])


# ---------------------------------------------------------------- load
prog("loading headline arrays")
ROWS = {}
for split in ["cv5", "lso", "r2o"]:
    ROWS[("DEFAULT", split)] = load(f"j4/{split}.npz", "ref_R3")
    ROWS[("FAST", split)] = load(f"p3/{split}.npz", "C_R3")
    ROWS[("v3_clean", split)] = load(f"j1/{split}.npz", "A")
    ROWS[("reorder", split)] = load(f"j1/{split}.npz", "B")
NAMES = ["DEFAULT", "FAST", "v3_clean", "reorder"]
LABEL = {"DEFAULT": "DEFAULT: reorder + walk limit 3 (entry)", "FAST": "FAST: policy C + reorder + walk limit 3",
         "v3_clean": "v3_clean (committed)", "reorder": "reorder, no walk limit"}

# ---------------------------------------------------------------- 1 headline
prog("headline table")
print("\n## 1. Headline (all 40 volumes, 25,346 starts each)")
print("| controller | cv5 exact / images | lso exact / images (p90) | r2o exact / images |")
print("|---|---|---|---|")
for nm in NAMES:
    s = {sp: stats(ROWS[(nm, sp)]) for sp in ["cv5", "lso", "r2o"]}
    assert all(x["n"] == 25346 for x in s.values())
    print(f"| {LABEL[nm]} | {s['cv5']['exact']:.2f}% / {s['cv5']['img']:.2f} | {s['lso']['exact']:.2f}% / {s['lso']['img']:.2f} ({s['lso']['p90']:.0f}) "
          f"| {s['r2o']['exact']:.2f}% / {s['r2o']['img']:.2f} |")
print("\nlso: success within a budget (true reruns) and closeness")
print("| controller | @10 | @12 | @15 | @20 | @25 | within 1 step | within 2 steps |")
print("|---|---|---|---|---|---|---|---|")
for nm in NAMES:
    s = stats(ROWS[(nm, "lso")])
    print(f"| {nm} | " + " | ".join(f"{s[f'@{b}']:.1f}%" for b in BUD) + f" | {s['w1']:.1f}% | {s['w2']:.1f}% |")
ref = {"v3_clean": (83.0, 18.74), "reorder": (84.87, 16.98), "DEFAULT": (85.63, 16.89)}
for nm, (e, i) in ref.items():
    s = stats(ROWS[(nm, "lso")])
    ok = abs(s["exact"] - e) < 0.05 + (0.005 if nm != "v3_clean" else 0.05) and abs(s["img"] - i) < 0.006
    print(f"check lso {nm}: {s['exact']:.3f}% / {s['img']:.3f} vs required {e} / {i}: {'OK' if ok else 'MISMATCH'}")
print("\nPaired differences, all 40 (95% interval from resampling volumes):")
for sp in ["cv5", "lso", "r2o"]:
    for a, b in [("DEFAULT", "v3_clean"), ("DEFAULT", "reorder"), ("FAST", "DEFAULT")]:
        d = boot(ROWS[(a, sp)], ROWS[(b, sp)], VOLS)
        print(f"  {sp} {a} - {b}: {d[0]:+.2f} points ({d[1]:+.2f} to {d[2]:+.2f}), {d[3]:+.2f} images ({d[4]:+.2f} to {d[5]:+.2f}); worst volumes {worst(ROWS[(a, sp)], ROWS[(b, sp)])}")

# ---------------------------------------------------------------- 2 scoring days, opened once
prog("scoring days (opened once)")
CV = [v for v in VOLS if DAY[v] in CHOOSE]
SV = [v for v in VOLS if DAY[v] in SCORE]
print(f"\n## 2. lso, choosing days ({len(CV)} volumes) vs scoring days ({len(SV)} volumes)")
print("| controller | choosing days | scoring days | " + " | ".join(SCORE + CHOOSE) + " |")
print("|---|---|---|" + "---|" * 7)
for nm in NAMES:
    R = ROWS[(nm, "lso")]
    c, s = stats(R, CV), stats(R, SV)
    per = [stats(R, [v for v in VOLS if DAY[v] == d]) for d in SCORE + CHOOSE]
    print(f"| {nm} | {c['exact']:.2f}% / {c['img']:.2f} | {s['exact']:.2f}% / {s['img']:.2f} | " +
          " | ".join(f"{p['exact']:.1f}% / {p['img']:.2f}" for p in per) + " |")
print("\nPaired differences under lso (95% interval from resampling volumes of that group):")
for a, b in [("DEFAULT", "v3_clean"), ("DEFAULT", "reorder"), ("FAST", "DEFAULT"), ("reorder", "v3_clean")]:
    for g, vs in [("choosing", CV), ("scoring", SV)]:
        d = boot(ROWS[(a, "lso")], ROWS[(b, "lso")], vs)
        print(f"  {g:8s} {a} - {b}: {d[0]:+.2f} points ({d[1]:+.2f} to {d[2]:+.2f}), {d[3]:+.2f} images ({d[4]:+.2f} to {d[5]:+.2f})")
print("Per scoring-day volume, lso exact (DEFAULT / reorder / v3_clean / FAST):")
for v in SV:
    print("  " + v + " " + " / ".join(f"{100 * ROWS[(nm, 'lso')]['50'][v][:, 0].mean():.1f}" for nm in ["DEFAULT", "reorder", "v3_clean", "FAST"]))

# ---------------------------------------------------------------- 3 per volume
prog("per-volume table")
print("\n## 3. DEFAULT under lso, per volume, sorted by exact success")
R = ROWS[("DEFAULT", "lso")]
rows = sorted(((100 * R["50"][v][:, 0].mean(), R["50"][v][:, 1].mean(), v) for v in VOLS))
for e, i, v in rows:
    print(f"  {v} {DAY[v]} {'scoring ' if DAY[v] in SCORE else 'choosing'} {'raster ' if int(v[4:]) <= 13 else 'outward'} {e:5.1f}% {i:5.2f} images (n={len(R['50'][v])})")

# ---------------------------------------------------------------- 4 candidates and failures
prog("candidates not entered (lso, vs DEFAULT and vs reorder)")
CAND = [
    ("S OR column 132 gate, no walk limit (J7)", load("j7/lso.npz", "orS_c132"), load("j7/r2o.npz", "orS_c132")),
    ("adaptive probing E T1_3 + walk limit 3 (J8)", load("j8/lso_E.npz", "ET1_3_R3"), None),
    ("early stop fp_rel20, no walk limit (J3/J4)", load("j4/lso.npz", "fp_rel20"), load("j4/r2o.npz", "fp_rel20")),
    ("early stop fp_rel20 + walk limit 3 (J4)", load("j4/lso.npz", "fp_rel20_R3"), load("j4/r2o.npz", "fp_rel20_R3")),
    ("fast early stop abs05m2, no walk limit (J3)", load("j3/lso.npz", "fast"), load("j3/r2o.npz", "fast")),
    ("second jump nb_m6, no walk limit (J5)", load("j5/lso.npz", "nb_m6"), load("j5/r2o.npz", "nb_m6")),
    ("second jump nb_m6 + walk limit 3 (J5)", load("j5/lso.npz", "nb_m6_R3"), load("j5/r2o.npz", "nb_m6_R3")),
    ("near-weighted ranker b (J2)", load("j2/lso.npz", "b"), load("j2/r2o.npz", "b")),
    ("0.97 ranker override c (J2)", load("j2/lso.npz", "c"), load("j2/r2o.npz", "c")),
    ("both add-backs d (J2)", load("j2/lso.npz", "d"), load("j2/r2o.npz", "d")),
    ("policy C, no walk limit (P3)", load("p3/lso.npz", "C"), load("p3/r2o.npz", "C")),
    ("policy D + walk limit 3 (P3)", load("p3/lso.npz", "D_R3"), load("p3/r2o.npz", "D_R3")),
    ("pixel ranker, raster-only net on outward (G3 B, post hoc)", load_g3_hybrid("pix"), None),
]
print("\n## 4. Candidates (lso all 40; differences paired, 95% interval over volumes)")
for nm, Rl, Rr in CAND:
    s = stats(Rl)
    dD = boot(Rl, ROWS[("DEFAULT", "lso")], VOLS)
    dB = boot(Rl, ROWS[("reorder", "lso")], VOLS)
    line = (f"  {nm}: lso {s['exact']:.2f}% / {s['img']:.2f}; vs DEFAULT {dD[0]:+.2f} ({dD[1]:+.2f} to {dD[2]:+.2f}) points, "
            f"{dD[3]:+.2f} images; vs reorder {dB[0]:+.2f} ({dB[1]:+.2f} to {dB[2]:+.2f}), {dB[3]:+.2f} images; worst vs reorder {worst(Rl, ROWS[('reorder', 'lso')])}")
    if Rr is not None:
        r = stats(Rr)
        dr = boot(Rr, ROWS[("reorder", "r2o")], VOLS)
        line += f"; r2o {r['exact']:.2f}% / {r['img']:.2f} ({dr[0]:+.2f} points vs reorder)"
    print(line)

# ---------------------------------------------------------------- 5 consistency checks between job arrays
prog("consistency checks between job arrays")
print("\n## 5. Cross-checks (success and images equal on every episode)")
chk = [
    ("J4 ref == J1 B (lso)", load("j4/lso.npz", "ref"), ROWS[("reorder", "lso")]),
    ("J4 ref == J1 B (r2o)", load("j4/r2o.npz", "ref"), ROWS[("reorder", "r2o")]),
    ("J4 ref == J1 B (cv5)", load("j4/cv5.npz", "ref"), ROWS[("reorder", "cv5")]),
    ("P3 ref_R3 == J4 ref_R3 (lso)", load("p3/lso.npz", "ref_R3"), ROWS[("DEFAULT", "lso")]),
    ("P3 ref_R3 == J4 ref_R3 (r2o)", load("p3/r2o.npz", "ref_R3"), ROWS[("DEFAULT", "r2o")]),
    ("P3 ref_R3 == J4 ref_R3 (cv5)", load("p3/cv5.npz", "ref_R3"), ROWS[("DEFAULT", "cv5")]),
    ("J5 ref_R3 == J4 ref_R3 (lso)", load("j5/lso.npz", "ref_R3"), ROWS[("DEFAULT", "lso")]),
    ("J3 default == J4 fp_rel20 (lso)", load("j3/lso.npz", "default"), load("j4/lso.npz", "fp_rel20")),
    ("J7 S == J1 B (lso)", load("j7/lso.npz", "S"), ROWS[("reorder", "lso")]),
    ("J2 a == J1 B (lso)", load("j2/lso.npz", "a"), ROWS[("reorder", "lso")]),
    ("G3 hybrid feat == J1 B (lso)", load_g3_hybrid("feat"), ROWS[("reorder", "lso")]),
]
for nm, a, b in chk:
    print(f"  {nm}: {'identical' if same(a, b) else 'DIFFERENT'}")
# real-code / official files from J6a
prog("real code and official simulator files (J6a)")
z = np.load(os.path.join(O, "j6", "real_table_cv5_wl3.npz"))
print("  real_table_cv5_wl3.npz keys:", z.files[:6], "...")
try:
    Rc = ROWS[("DEFAULT", "cv5")]
    n_eq = 0
    for v in VOLS:
        if v in z.files:
            a = z[v]
            n_eq += int((a[:, :2] == Rc["50"][v][:, :2]).all(1).sum() if a.shape[0] == len(Rc["50"][v]) else 0)
    print(f"  real code walk limit 3 vs J4 ref_R3 cv5, success and images equal on {n_eq} of 25346 episodes")
except Exception as e:  # layout differs; reported as not re-checked
    print("  real-code layout not matched here:", e)
zf = np.load(os.path.join(O, "j6", "real_table_cv5_wl3_fast.npz"))
Rf = ROWS[("FAST", "cv5")]["50"]
n_eq = sum(int((zf[v][:, :2] == Rf[v][:, :2]).all(1).sum()) for v in VOLS if v in zf.files)
print(f"  real code FAST vs P3 C_R3 cv5, success and images equal on {n_eq} of 25346 episodes")
for f in ["official_wl3.npz", "official_fast_wl3.npz"]:
    z = np.load(os.path.join(O, "j6", f))
    R = z["R"]
    agree = int(((R[:, 0:5] == R[:, 5:10]).all(1) & (R[:, 5:10] == R[:, 10:15]).all(1)).sum())
    print(f"  {f}: {len(R)} episodes, official = table = replay on {agree}; official {100 * R[:, 0].mean():.1f}% / {R[:, 1].mean():.2f} images")

prog("FAST vs DEFAULT by group (lso)")
for g, vs in [("raster", VOLS[:13]), ("outward", VOLS[13:]), ("choosing", CV)]:
    a, b = stats(ROWS[("FAST", "lso")], vs), stats(ROWS[("DEFAULT", "lso")], vs)
    print(f"  {g}: FAST {a['exact']:.2f}% / {a['img']:.2f}, DEFAULT {b['exact']:.2f}% / {b['img']:.2f}")
prog("done")
