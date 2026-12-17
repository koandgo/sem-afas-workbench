"""G2: pixel ranker retrained for the decisions the reorder finish makes; raster-trained, outward-tested (r2o).

    python night2/g2_pixrank.py --train [--smoke]     GPU: train on vol_01-13, write rating tables for vol_14-40 (~20 min)
    python night2/g2_pixrank.py --eval                CPU (1 process, 2 threads): pair accuracy + end to end (~15-20 min)
    python night2/g2_pixrank.py --report              section tables from the saved arrays (seconds)

Changes from night/g01_pixrank.py (G1 found confident wrong answers at the optimum on stig knobs, linked to training on
outward volumes' cross-shell pairs, and decisions at the optimum were ~1-3% of pairs):
  * pairs: only the six one-step single-knob moves (the only comparisons the finish makes); label = partner has the
    smaller L1 distance to the optimum (never a tie for a one-step single-knob move)
  * anchors: recorded frames within 3 steps on every knob (as v3_clean's rank_data), SAMPLED with probability
    proportional to 1 / (1 + anchor L1 distance)^2 (fc13_ranker 'near' weighting)
  * recorded frames only (no synthetic margin frames, never in training or as an input)
  * input: two 256x256 crops (same window), EACH STANDARDISED BY ITS OWN MEAN AND STANDARD DEVIATION (no absolute
    brightness or gain), plus the move d.  No magnification, DAC, volume id, absolute position, lattice size, order.
  * the comparison is antisymmetric by construction: logit(A->B, d) = h(A, B, d) - h(B, A, -d), so P(A->B) = 1 - P(B->A)
  * test time: logits averaged over 5 windows (centre + 4 corners); fixed rule, not tuned
Weights at the end of training are used (no selection on held-out volumes).

Tables written (layout of the feature ranker's P in finish/dump/<vol>.npz): night2/out/g2/tab/<vol>.npz key Ppix,
shape (table rows, 6), direction d = 2*axis + (0 for +1, 1 for -1); value = P(neighbour d closer than this row);
NaN where this row or the neighbour is a synthetic margin frame (no pixels exist in the replay).
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "v3_clean")); sys.path.insert(0, str(ROOT / "finish"))
import env

OUT = HERE / "out" / "g2"
FR, IX = ROOT / "night" / "cache" / "frames_u8.npy", ROOT / "night" / "cache" / "frames_index.npz"
J1 = HERE / "out" / "j1"
E = np.eye(3, dtype=int)
DIRS = np.array([sg * E[ax] for ax in range(3) for sg in (1, -1)])
LV = 133
H = W = 388
CROP, BATCH, LR, AUX_W = 256, 128, 2e-3, 0.2
SAMPLES = 1_000_000                       # pair samples seen in training (about 20 min at ~850 pairs/s)
CAP_MIN = 40.0                            # hard training cap
WINDOWS = [((H - CROP) // 2, (W - CROP) // 2), (0, 0), (0, W - CROP), (H - CROP, 0), (H - CROP, W - CROP)]
ALL = [f"vol_{i:02d}" for i in range(1, 41)]
RASTER, OUTWARD = ALL[:13], ALL[13:]
DAYS = {"03-29": range(1, 8), "04-03": range(8, 14), "08-24": range(14, 16), "08-27": range(16, 18),
        "10-08": range(18, 25), "10-29": range(25, 32), "10-31": range(32, 41)}
DAY_OF = {f"vol_{i:02d}": d for d, r in DAYS.items() for i in r}
CHOOSING = ("03-29", "08-24", "10-08", "10-31")
T0 = time.time()


def log(m):
    print(f"[g {time.strftime('%H:%M:%S')} {time.time() - T0:6.0f}s] {m}", flush=True)


# ------------------------------------------------------------------------------------------------ data
def load_frames(vols):
    """Frames of the given volumes into RAM; returns (frames, {vol: table row -> local frame index (-1 synthetic)})."""
    fr = np.load(FR, mmap_mode="r")
    ix = dict(np.load(IX))
    st = ix["start"]
    parts, maps, k = [], {}, 0
    for i, v in enumerate(vols):
        n = int(v[-2:])
        a, b = int(st[n - 1]), int(st[n])
        parts.append(np.ascontiguousarray(fr[a:b]))
        m = ix[f"map_{v}"].astype(np.int64)
        maps[v] = np.where(m >= 0, m - a + k, -1)
        k += b - a
        if (i + 1) % 5 == 0 or i + 1 == len(vols):
            log(f"frames loaded {i + 1}/{len(vols)} volumes ({k} frames)")
    return np.concatenate(parts), maps


def pairs(vols, maps, ob=False, rtr=3):
    """One-step single-knob pairs, anchors recorded within rtr steps (Chebyshev), partner recorded.
    ob: in vol_14-40 keep only pairs inside one recording shell (same Chebyshev distance)."""
    FA, FB, D, Y, W8, L1 = [], [], [], [], [], []
    for v in vols:
        t = env.table(v)
        ra = np.flatnonzero(t.recorded & (np.abs(t.off).max(1) <= rtr))
        la = np.abs(t.off[ra]).sum(1)
        for d in DIRS:
            rb = t.rows(t.off[ra] + d)
            ok = rb >= 0
            ok[ok] &= t.recorded[rb[ok]]
            if ob and int(v[-2:]) >= 14:
                ok &= np.abs(t.off[ra]).max(1) == np.abs(t.off[ra] + d).max(1)
            lb = np.abs(t.off[ra] + d).sum(1)
            FA.append(maps[v][ra[ok]]); FB.append(maps[v][rb[ok]]); D.append(np.tile(d, (ok.sum(), 1)))
            Y.append(lb[ok] < la[ok]); W8.append(1.0 / (1 + la[ok]) ** 2); L1.append(la[ok])
    P = {"fa": np.concatenate(FA), "fb": np.concatenate(FB), "d": np.vstack(D).astype(np.float32),
         "y": np.concatenate(Y).astype(np.float32), "w": np.concatenate(W8), "l1": np.concatenate(L1)}
    assert (P["fa"] >= 0).all() and (P["fb"] >= 0).all()
    return P


def pair_summary(P):
    w = P["w"] / P["w"].sum()
    return {"pairs": int(len(P["y"])), "pos_share": float(P["y"].mean()),
            "share_with_opt_unweighted": float((P["l1"] == 0).mean() * 2), "share_anchor_l1_le1_unweighted": float((P["l1"] <= 1).mean()),
            "sampling_mass_anchor_l1": {int(k): float(w[P["l1"] == k].sum()) for k in range(0, 10) if (P["l1"] == k).any()}}


# ------------------------------------------------------------------------------------------------ model
def build_net():
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self, ch=(32, 64, 96, 128, 192)):
            super().__init__()
            lay, c0 = [], 1
            for c in ch:
                lay += [nn.Conv2d(c0, c, 3, 2, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                        nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True)]
                c0 = c
            self.f = nn.Sequential(*lay)
            self.head = nn.Sequential(nn.Linear(3 * c0 + 3, 256), nn.ReLU(inplace=True), nn.Linear(256, 1))
            self.aux = nn.Linear(c0, 3)          # training aid only: |offset| per knob of a single frame

        def enc(self, x):
            return self.f(x).mean((2, 3))

        def h(self, ea, eb, d):
            import torch
            return self.head(torch.cat([ea, eb, ea - eb, d], 1)).squeeze(1)

        def cmp(self, ea, eb, d):                # antisymmetric: P(A->B) = 1 - P(B->A)
            return self.h(ea, eb, d) - self.h(eb, ea, -d)
    return Net()


def std_crop(u8, dev):
    import torch
    x = torch.from_numpy(np.ascontiguousarray(u8)).to(dev).float()
    x = (x - x.mean((1, 2), keepdim=True)) / (x.std((1, 2), keepdim=True) + 1e-3)
    return x[:, None]


def rand_crops(frames, fa, fb, dev):
    import torch
    b = len(fa)
    y0 = np.random.randint(0, H - CROP + 1, b); x0 = np.random.randint(0, W - CROP + 1, b)
    buf = np.empty((2 * b, CROP, CROP), np.uint8)
    for i in range(b):
        buf[i] = frames[fa[i], y0[i]:y0[i] + CROP, x0[i]:x0[i] + CROP]
        buf[b + i] = frames[fb[i], y0[i]:y0[i] + CROP, x0[i]:x0[i] + CROP]
    x = std_crop(buf, dev)
    fy = torch.rand(b, device=dev) < 0.5           # 180-degree turn (keeps the streak direction meaning of d)
    return torch.where(fy.repeat(2)[:, None, None, None], x.flip(2, 3), x)


def train(P, frames, samples, cap_min, tag, seed=0):
    import torch
    import torch.nn.functional as TF
    torch.manual_seed(seed); np.random.seed(seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_net().to(dev)
    steps = samples // BATCH
    prob = P["w"] / P["w"].sum()
    idx_all = np.random.choice(len(prob), steps * BATCH, p=prob)        # weighted sampling of pairs, fixed up front
    G = {k: torch.from_numpy(P[k]).to(dev) for k in ("d", "y")}
    offs = {}
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    model.train()
    t0 = tl = time.time()
    rl = ra = rn = 0.0
    stop = "sample limit"
    log(f"{tag}: training on {len(prob)} distinct pairs, {steps} steps of {BATCH} ({samples} samples), cap {cap_min:.0f} min, device {dev}")
    for step in range(steps):
        el = time.time() - t0
        if el > cap_min * 60:
            stop = "time cap"; break
        prog = step / steps
        for g in opt.param_groups:
            g["lr"] = LR * min(1.0, (step + 1) / 200) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * prog)))
        bn = idx_all[step * BATCH:(step + 1) * BATCH]
        b = torch.from_numpy(bn).to(dev)
        x = rand_crops(frames, P["fa"][bn], P["fb"][bn], dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            e = model.enc(x)
            ea, eb = e[:len(bn)], e[len(bn):]
            logit = model.cmp(ea, eb, G["d"][b])
            aux = model.aux(e)
        y = G["y"][b]
        tgt = torch.from_numpy(np.concatenate([P["absa"][bn], P["absb"][bn]])).to(dev)
        loss_c = TF.binary_cross_entropy_with_logits(logit.float(), y)
        loss = loss_c + AUX_W * TF.smooth_l1_loss(aux.float(), tgt)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        if step % 10 == 0:
            rl += loss_c.item(); ra += float(((logit > 0) == (y > 0.5)).float().mean()); rn += 1
        if time.time() - tl >= 30:
            tl = time.time(); el = tl - t0
            rate = (step + 1) * BATCH / el
            left = min(cap_min * 60 - el, (steps - step - 1) * BATCH / rate)
            log(f"{tag}: step {step + 1}/{steps} loss {rl / max(rn, 1):.4f} train acc {ra / max(rn, 1):.3f} {rate:.0f} pairs/s "
                f"elapsed {el / 60:.1f} min, ~{left / 60:.1f} min left in training")
            if not math.isfinite(rl):
                raise RuntimeError("loss not finite")
            rl = ra = rn = 0.0
    info = {"steps": step + 1, "seconds": time.time() - t0, "stop": stop}
    return model, info


def tables(model, frames, maps, vols, outdir, tag):
    """Rating table per volume (layout of the feature ranker's P): Ppix (rows, 6), logits averaged over 5 windows."""
    import torch
    dev = next(model.parameters()).device
    model.eval()
    outdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with torch.no_grad():
        for k, v in enumerate(vols):
            t = env.table(v)
            m = maps[v]
            rec = np.flatnonzero(m >= 0)
            fidx = m[rec]
            Em = []
            for (y0, x0) in WINDOWS:
                out = []
                for i in range(0, len(fidx), 256):
                    x = std_crop(frames[fidx[i:i + 256], y0:y0 + CROP, x0:x0 + CROP], dev)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                        out.append(model.enc(x).float())
                Em.append(torch.cat(out))
            pos = np.full(len(t.off), -1, np.int64); pos[rec] = np.arange(len(rec))
            Pp = np.full((len(t.off), 6), np.nan, np.float32)
            for d in range(6):
                rb = t.rows(t.off[rec] + DIRS[d])
                ok = rb >= 0
                ok[ok] &= m[rb[ok]] >= 0
                ia = torch.from_numpy(pos[rec[ok]]).to(dev); ib = torch.from_numpy(pos[rb[ok]]).to(dev)
                dd = torch.from_numpy(np.tile(DIRS[d], (int(ok.sum()), 1)).astype(np.float32)).to(dev)
                lg = torch.stack([model.cmp(Ew[ia], Ew[ib], dd) for Ew in Em]).mean(0)
                Pp[rec[ok], d] = torch.sigmoid(lg).cpu().numpy()
            np.savez(outdir / f"{v}.npz", Ppix=Pp, tag=tag)
            el = time.time() - t0
            log(f"{tag}: table {v} written ({k + 1}/{len(vols)}), ~{el / (k + 1) * (len(vols) - k - 1):.0f}s left")


def make_pairs(vols, maps, ob=False):
    P = pairs(vols, maps, ob)
    # aux targets: |offset| per knob of A and B, rebuilt in the same order as pairs()
    absa, absb = [], []
    for v in vols:
        t = env.table(v)
        ra = np.flatnonzero(t.recorded & (np.abs(t.off).max(1) <= 3))
        for d in DIRS:
            rb = t.rows(t.off[ra] + d)
            ok = rb >= 0
            ok[ok] &= t.recorded[rb[ok]]
            if ob and int(v[-2:]) >= 14:
                ok &= np.abs(t.off[ra]).max(1) == np.abs(t.off[ra] + d).max(1)
            absa.append(np.abs(t.off[ra[ok]])); absb.append(np.abs(t.off[ra[ok]] + d))
    P["absa"] = np.vstack(absa).astype(np.float32); P["absb"] = np.vstack(absb).astype(np.float32)
    assert len(P["absa"]) == len(P["y"])
    return P


def run_train(smoke=False):
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    frames, maps = load_frames(RASTER + OUTWARD)
    P = make_pairs(RASTER, maps)
    S = pair_summary(P)
    log(f"pairs: {json.dumps(S)}")
    samples = 20_000 if smoke else SAMPLES
    model, info = train(P, frames, samples, 3 if smoke else CAP_MIN, "r2o")
    info.update(S)
    tdir = OUT / ("tab_smoke" if smoke else "tab")
    vols = OUTWARD[:3] if smoke else OUTWARD
    tables(model, frames, maps, vols, tdir, "r2o")
    if not smoke:
        torch.save(model.state_dict(), OUT / "model_r2o.pt")
    (OUT / ("train_smoke.json" if smoke else "train.json")).write_text(json.dumps(info, indent=1))
    log(f"training done: {json.dumps(info)}")


# ------------------------------------------------------------------------------------------------ evaluation
class CountP:
    """Rating table seen by simulate: the chosen combination; where the pixel table has no value (a synthetic margin
    frame is involved) the feature ranker's value is used, and that use is counted."""

    def __init__(self, T, Pp):
        self.T, self.miss, self.n, self.Pp = T, 0, 0, Pp

    def __getitem__(self, k):
        self.n += 1
        if not np.isfinite(self.Pp[k]):
            self.miss += 1
        return self.T[k]


def combos(Pf, Pp):
    fill = np.where(np.isfinite(Pp), Pp, Pf)
    return {"feat": Pf, "mean": (Pf + fill) / 2, "pix": fill}


RULES = ["feat", "mean", "pix"]
RULE_NAME = {"feat": "sharper AND feature ranker > 0.2 (reference)", "mean": "sharper AND mean(pixel, feature) > 0.2",
             "pix": "sharper AND pixel ranker > 0.2"}
BUDGETS = [50, 25, 20, 15, 12, 10]


def pair_eval(v, Pf, Pp):
    """Pairs with B within 2 steps (Chebyshev) of the optimum, single-knob neighbour N, both recorded."""
    t = env.table(v)
    lv = t.F[:, LV]
    G2 = np.array([[a, b, c] for a in range(-2, 3) for b in range(-2, 3) for c in range(-2, 3)])
    rb = t.rows(G2)
    out = {}
    R = {k: [] for k in ("y", "same", "pix", "feat", "mean", "sharp", "l1")}
    for d in range(6):
        rn = t.rows(G2 + DIRS[d])
        ok = (rb >= 0) & (rn >= 0)
        ok[ok] &= t.recorded[rb[ok]] & t.recorded[rn[ok]]
        a, n = rb[ok], rn[ok]
        R["y"].append(np.abs(G2[ok] + DIRS[d]).sum(1) < np.abs(G2[ok]).sum(1))
        R["same"].append(np.abs(G2[ok]).max(1) == np.abs(G2[ok] + DIRS[d]).max(1))
        R["pix"].append(Pp[a, d]); R["feat"].append(Pf[a, d]); R["mean"].append((Pp[a, d] + Pf[a, d]) / 2)
        R["sharp"].append((lv[n] > lv[a]).astype(float)); R["l1"].append(np.abs(G2[ok]).sum(1))
    R = {k: np.concatenate(x) for k, x in R.items()}
    for k in ("pix", "feat", "mean", "sharp"):
        c = (R[k] > 0.5) == R["y"]
        out[k] = {"all": [int(c.sum()), len(c)], "same": [int(c[R["same"]].sum()), int(R["same"].sum())],
                  "cross": [int(c[~R["same"]].sum()), int((~R["same"]).sum())], "l1le1": [int(c[R["l1"] <= 1].sum()), int((R["l1"] <= 1).sum())]}
    r0 = t.rows(np.zeros((1, 3), int))[0]
    rn = t.rows(DIRS)
    for k, T in (("pix", Pp), ("feat", Pf), ("mean", (Pp + Pf) / 2)):
        out[k]["opt_bad"] = int((T[r0] > 0.5).any())
        out[k]["refuse"] = int(sum(not (T[rn[d], d ^ 1] > 0.2) for d in range(6)))
        out[k]["leave"] = int(sum((T[r0, d] > 0.2) and (lv[rn[d]] > lv[r0]) for d in range(6)))
    return out


def run_eval(tabdir=None, tag="r2o", vols=None, dump=None, dirm_path=None):
    import joblib
    from fc02_skip import simulate
    tabdir = tabdir or OUT / "tab"
    vols = vols or OUTWARD
    if dump is None:      # J1's r2o dumps, or the identical ones from g2_r2o_models.py
        dump = next((d for d in (J1 / "dump" / "r2o", OUT / "dump_r2o") if all((d / f"{v}.npz").exists() for v in vols)), None)
        if dump is None:
            raise SystemExit("r2o dumps not found: run night2/g2_r2o_models.py or wait for J1")
    if dirm_path is None:
        k = __import__("hashlib").md5(",".join(sorted(RASTER)).encode()).hexdigest()[:10]
        cands = [J1 / "cache" / f"dir_all_{k}.joblib", OUT / "cache" / f"dir_all_{k}.joblib", ROOT / "finish" / "cache" / f"dir_all_{k}.joblib"]
        dirm_path = next((c for c in cands if c.exists()), None)
        if dirm_path is None:
            raise SystemExit(f"r2o direction models not found ({cands}); J1 must finish its r2o part first")
    dirm = joblib.load(dirm_path)
    log(f"eval {tag}: {len(vols)} volumes, direction models {dirm_path.name}, dumps {dump}")
    res, pe = {}, {}
    total = len(vols) * len(RULES) * len(BUDGETS)
    done, t0 = 0, time.time()
    for v in vols:
        t = env.table(v)
        z = np.load(dump / f"{v}.npz")
        s, u, Pf = z["s"], z["u"], z["P"]
        Pp = np.load(tabdir / f"{v}.npz")["Ppix"]
        pe[v] = pair_eval(v, Pf, Pp)
        C = combos(Pf, Pp)
        for r in RULES:
            for B in BUDGETS:
                cp = CountP(C[r], Pp)
                info = {}
                ok, n = simulate(t, s, u, cp, dirm, 0.0, pthr=0.2, max_steps=B, order="model", info=info)
                fin = np.array([(99, 99, 99) if q is None else q for q in info["b"]], int)
                res[f"{r}|{B}|{v}"] = np.column_stack([ok, n, fin]).astype(np.int16)
                res[f"{r}|{B}|{v}|miss"] = np.array([cp.miss, cp.n])
                done += 1
                el = time.time() - t0
                if B == 50 or done == total:
                    log(f"{v} {r:4s} budget {B}: {100 * ok.mean():5.1f}% / {n.mean():5.2f} (pixel value missing in {cp.miss} of {cp.n} lookups); "
                        f"{done}/{total} replays, ~{el / done * (total - done) / 60:.1f} min left")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{tag}.npz", **res)
    (OUT / f"pairs_{tag}.json").write_text(json.dumps(pe, indent=1))
    return res, pe


# ------------------------------------------------------------------------------------------------ report
def boot(Va, Vb, vols, nb=2000):
    na = np.array([len(Va[v]) for v in vols], float)
    de = np.array([Va[v][:, 0].sum() - Vb[v][:, 0].sum() for v in vols], float)
    di = np.array([Va[v][:, 1].astype(float).sum() - Vb[v][:, 1].astype(float).sum() for v in vols])
    idx = np.random.default_rng(0).integers(0, len(vols), (nb, len(vols)))
    be, bi = de[idx].sum(1) / na[idx].sum(1), di[idx].sum(1) / na[idx].sum(1)
    return (100 * de.sum() / na.sum(), *(100 * np.percentile(be, [2.5, 97.5])), di.sum() / na.sum(), *np.percentile(bi, [2.5, 97.5]))


def load_res(tag):
    z = np.load(OUT / f"{tag}.npz")
    R = {}
    for k in z.files:
        p = k.split("|")
        if len(p) == 3:
            R.setdefault(p[0], {}).setdefault(int(p[1]), {})[p[2]] = z[k]
    return R, z


def stats(R, r, vols):
    A = np.vstack([R[r][50][v] for v in vols])
    fin = np.abs(A[:, 2:5]).max(1)
    o = dict(exact=100 * A[:, 0].mean(), img=A[:, 1].mean(), p90=np.percentile(A[:, 1], 90), w1=100 * (fin <= 1).mean(), w2=100 * (fin <= 2).mean())
    for B in (10, 12, 15, 20, 25):
        o[f"b{B}"] = 100 * np.concatenate([R[r][B][v][:, 0] for v in vols]).mean()
    return o


def report(tag="r2o"):
    R, z = load_res(tag)
    pe = json.loads((OUT / f"pairs_{tag}.json").read_text())
    vols = sorted(R["feat"][50])
    choosing = [v for v in vols if DAY_OF[v] in CHOOSING]
    L = ["| rule | exact | images mean / p90 | within 1 | within 2 | @10 | @12 | @15 | @20 | @25 | choosing days (exact / images) | vs reference: points (95%) | images (95%) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in RULES:
        o = stats(R, r, vols); c = stats(R, r, choosing)
        if r == "feat":
            tail = "reference | |"
        else:
            d = boot(R[r][50], R["feat"][50], vols)
            tail = f"{d[0]:+.2f} ({d[1]:+.2f} to {d[2]:+.2f}) | {d[3]:+.2f} ({d[4]:+.2f} to {d[5]:+.2f}) |"
        L.append(f"| {RULE_NAME[r]} | {o['exact']:.1f}% | {o['img']:.2f} / {o['p90']:.0f} | {o['w1']:.1f}% | {o['w2']:.1f}% | "
                 + " | ".join(f"{o[f'b{B}']:.1f}%" for B in (10, 12, 15, 20, 25)) + f" | {c['exact']:.1f}% / {c['img']:.2f} | {tail}")
    L.append("")
    L.append("Pairs within 2 steps of the optimum (single-knob neighbour, both recorded), % right; at the optimum: volumes whose optimum is rated worse than a neighbour, refused moves onto the optimum (of 6 per volume):")
    L.append("")
    L.append("| rating | all pairs | same shell | cross shell | anchor 0-1 steps | bad optima | refused moves onto optimum |")
    L.append("|---|---|---|---|---|---|---|")
    for k in ("pix", "feat", "mean", "sharp"):
        s = {g: np.sum([pe[v][k][g] for v in vols], 0) for g in ("all", "same", "cross", "l1le1")}
        extra = (f"{sum(pe[v][k]['opt_bad'] for v in vols)} of {len(vols)} | {sum(pe[v][k]['refuse'] for v in vols)} of {6 * len(vols)}" if k != "sharp" else "- | -")
        L.append(f"| {k} | " + " | ".join(f"{100 * s[g][0] / s[g][1]:.1f}%" for g in ("all", "same", "cross", "l1le1")) + f" | {extra} |")
    L.append("")
    L.append("Per volume, exact success (feature / mean / pixel), volumes that change by 2 points or more:")
    L.append("")
    worst = {}
    cells = []
    for v in vols:
        e = {r: 100 * R[r][50][v][:, 0].mean() for r in RULES}
        worst[v] = min(e["mean"] - e["feat"], e["pix"] - e["feat"])
        if max(abs(e["mean"] - e["feat"]), abs(e["pix"] - e["feat"])) >= 2:
            cells.append(f"{v[-2:]}: {e['feat']:.0f} / {e['mean']:.0f} / {e['pix']:.0f}")
    L.append("; ".join(cells) or "none")
    for r in ("mean", "pix"):
        lose = [(v, 100 * (R[r][50][v][:, 0].mean() - R["feat"][50][v][:, 0].mean())) for v in vols]
        mn = min(lose, key=lambda x: x[1])
        L.append(f"\n{r}: largest loss {mn[0]} {mn[1]:+.1f} points; volumes losing > 10 points: {sum(x[1] < -10 for x in lose)}")
    miss = {r: np.sum([z[f"{r}|50|{v}|miss"] for v in vols], 0) for r in RULES}
    L.append(f"\nPixel value missing (synthetic margin frame) in {miss['pix'][0]} of {miss['pix'][1]} rating lookups (pixel rule); the feature ranker's value was used there.")
    txt = "\n".join(L)
    (OUT / f"tables_{tag}.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)
    # gate (G3): a pixel rule beats the reference with the 95% interval's lower bound above zero AND no volume loses > 10
    gate = {}
    for r in ("mean", "pix"):
        d = boot(R[r][50], R["feat"][50], vols)
        lose = min(100 * (R[r][50][v][:, 0].mean() - R["feat"][50][v][:, 0].mean()) for v in vols)
        gate[r] = {"diff": d[0], "lo": d[1], "hi": d[2], "worst_vol": lose, "pass": bool(d[1] > 0 and lose >= -10)}
    print("GATE", json.dumps(gate))
    (OUT / f"gate_{tag}.json").write_text(json.dumps(gate, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.train:
        run_train(a.smoke)
    if a.eval:
        run_eval()
    if a.report or a.eval:
        report()


if __name__ == "__main__":
    main()
