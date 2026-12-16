"""G01: raw-pixel image comparison on the GPU.  A siamese CNN looks at two frames (A and a nearby frame B = A + d) and
says whether B is closer to the optimum than A.

CLEAN PROTOCOL: inputs are two crops of RECORDED frames, each standardised to zero mean / unit variance on its own
(removes brightness and gain), plus the relative move d between them (the controller knows its own moves).  No brightness
level, no magnification / DAC, no volume id, no absolute lattice position, no lattice size, no acquisition order, no
synthetic margin frames.  True offsets are used only for labels.  Held-out volumes are never used for model selection:
the weights at the end of training are the ones evaluated.

Needs night/cache/frames_u8.npy + frames_index.npz (g00_dump.py).  NIGHT_SMOKE=1: first split only, 2 minutes of training,
outputs to night/out/g01_pixrank_smoke/.
"""
import math
import os
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import torch
import torch.nn as nn
import torch.nn.functional as TF
import numpy as np
import nlib as L
from nlib import env

SMOKE = os.environ.get("NIGHT_SMOKE") == "1"
JOB = "g01_pixrank_smoke" if SMOKE else "g01_pixrank"
TITLE = "Raw-pixel image comparison (GPU)"
TRAIN_CAP_MIN = 2.0 if SMOKE else 30.0      # hard training time cap per split
TOTAL_CAP_MIN = 210.0                       # whole script: splits that cannot start in time are skipped
EVAL_RESERVE_MIN = 3.0                      # kept back per split for evaluation and report writing
MAX_EPOCHS = 12                             # training also stops after this many passes over the training pairs
BATCH, CROP, LR, AUX_W = 128, 256, 2e-3, 0.2
AUG = "rot180"                              # "rot180": both flips together (keeps the streak direction of astigmatism, so the
#                                             sign of d stays meaningful);  "flips": independent horizontal / vertical flips
PRINT_S = 20
H = W = 388
C0 = (H - CROP) // 2
E = L.E
D24 = np.array([s * E[a] for a in range(3) for s in (1, -1)]
               + [s1 * E[a] + s2 * E[b] for a in range(3) for b in range(a + 1, 3) for s1 in (1, -1) for s2 in (1, -1)]
               + [2 * s * E[a] for a in range(3) for s in (1, -1)])
OUT = L.OUT / JOB
OUT.mkdir(parents=True, exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T0 = time.time()


def log(msg):
    print(f"[{JOB} {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------------------- data
def load_frames():
    """All recorded frames as one uint8 array in RAM (3.8 GB).  They are NOT put on the GPU: with 8 GB of GPU memory that
    left too little for training and Windows fell back to slow shared memory (measured: 50 pairs/s instead of thousands)."""
    fr = np.load(L.CACHE / "frames_u8.npy", mmap_mode="r")
    ix = dict(np.load(L.CACHE / "frames_index.npz"))
    n = len(fr)
    assert fr.shape[1:] == (H, W) and n == len(ix["vol"])
    fz = np.empty((n, H, W), np.uint8)
    st = ix["start"]
    pr = L.Prog(len(st) - 1, f"{JOB} load frames to RAM")
    for k in range(len(st) - 1):
        fz[st[k]:st[k + 1]] = fr[st[k]:st[k + 1]]
        if (k + 1) % 5 == 0 or k + 2 == len(st):
            pr.n = k
            pr.tick("volumes")
    return fz, ix


def vol_pairs(v, ix, ob=False):
    """Pairs of one volume: anchor A recorded, within Chebyshev 3 of the optimum; B = A + d for the 24 moves; B recorded;
    label = B strictly closer to the optimum in L1 distance (ties dropped).  Returns table rows, frame indices, d, label."""
    t = env.table(v)
    m = ix[f"map_{v}"]
    ra0 = np.flatnonzero(t.recorded & (np.abs(t.off).max(1) <= 3))
    RA, RB, D, Y = [], [], [], []
    for d in D24:
        rb = t.rows(t.off[ra0] + d)
        ok = rb >= 0
        ok[ok] &= t.recorded[rb[ok]]
        la, lb = np.abs(t.off[ra0]).sum(1), np.abs(t.off[ra0] + d).sum(1)
        ok &= la != lb
        if ob and int(v[-2:]) >= 14:            # order-blind: in shell-ordered volumes use only pairs inside one acquisition shell
            ok &= np.abs(t.off[ra0]).max(1) == np.abs(t.off[ra0] + d).max(1)
        RA.append(ra0[ok]); RB.append(rb[ok]); D.append(np.tile(d, (ok.sum(), 1))); Y.append((lb < la)[ok])
    ra, rb = np.concatenate(RA), np.concatenate(RB)
    return {"ra": ra, "rb": rb, "fa": m[ra].astype(np.int64), "fb": m[rb].astype(np.int64), "d": np.vstack(D).astype(np.float32),
            "y": np.concatenate(Y).astype(np.float32), "offa": t.off[ra].astype(np.float32), "offb": t.off[rb].astype(np.float32)}


def std_crop(u8):
    """uint8 array (B, CROP, CROP) -> float tensor (B, 1, CROP, CROP) on the GPU, each crop standardised on its own."""
    x = torch.from_numpy(np.ascontiguousarray(u8)).to(DEV).float()
    x = (x - x.mean((1, 2), keepdim=True)) / (x.std((1, 2), keepdim=True) + 1e-3)
    return x[:, None]      # no channels_last: measured 4x SLOWER with it on this GPU / cuDNN build


def rand_crops(frames, fa, fb):
    """The SAME random window and the same flips for both frames of each pair.  Returns one tensor: all A crops, then all B crops."""
    b = len(fa)
    y0 = np.random.randint(0, H - CROP + 1, b)
    x0 = np.random.randint(0, W - CROP + 1, b)
    buf = np.empty((2 * b, CROP, CROP), np.uint8)
    for i in range(b):
        buf[i] = frames[fa[i], y0[i]:y0[i] + CROP, x0[i]:x0[i] + CROP]
        buf[b + i] = frames[fb[i], y0[i]:y0[i] + CROP, x0[i]:x0[i] + CROP]
    x = std_crop(buf)
    fy = torch.rand(b, device=DEV) < 0.5
    if AUG == "rot180":
        x = torch.where(fy.repeat(2)[:, None, None, None], x.flip(2, 3), x)
    else:
        fx = torch.rand(b, device=DEV) < 0.5
        x = torch.where(fy.repeat(2)[:, None, None, None], x.flip(2), x)
        x = torch.where(fx.repeat(2)[:, None, None, None], x.flip(3), x)
    return x


# ------------------------------------------------------------------------------------------------------------ model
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
        self.aux = nn.Linear(c0, 3)          # training aid only: |offset| per axis of a single frame

    def enc(self, x):
        return self.f(x).mean((2, 3))

    def cmp(self, ea, eb, d):
        return self.head(torch.cat([ea, eb, ea - eb, d], 1)).squeeze(1)


def train(model, P, frames, cap_s, tag):
    n = len(P["y"])
    spe = max(1, n // BATCH)
    max_steps = MAX_EPOCHS * spe
    G = {k: torch.from_numpy(P[k]).to(DEV) for k in ("d", "y", "offa", "offb")}
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    amp = DEV.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    model.train()
    t0 = tl = time.time()
    step, run_loss, run_acc, run_n, stop = 0, 0.0, 0.0, 0, None
    last = (float("nan"), float("nan"))
    log(f"{tag}: {n} training pairs, {spe} steps per epoch, cap {cap_s / 60:.1f} min or {MAX_EPOCHS} epochs")
    while stop is None:
        perm_np = np.random.permutation(n)
        perm = torch.from_numpy(perm_np).to(DEV)
        for i in range(spe):
            el = time.time() - t0
            prog = max(el / cap_s, step / max_steps)
            if prog >= 1:
                stop = "time cap" if el >= cap_s else "epoch limit"
                break
            for g in opt.param_groups:
                g["lr"] = LR * min(1.0, (step + 1) / 200) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * prog)))
            b = perm[i * BATCH:(i + 1) * BATCH]
            bn = perm_np[i * BATCH:(i + 1) * BATCH]
            x = rand_crops(frames, P["fa"][bn], P["fb"][bn])
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                e = model.enc(x)
                ea, eb = e[:len(b)], e[len(b):]
                logit = model.cmp(ea, eb, G["d"][b])
                aux = model.aux(e)
            y = G["y"][b]
            loss_c = TF.binary_cross_entropy_with_logits(logit.float(), y)
            loss = loss_c + AUX_W * TF.smooth_l1_loss(aux.float(), torch.cat([G["offa"][b], G["offb"][b]]).abs())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            step += 1
            if step % 10 == 0:
                run_loss += loss_c.item(); run_acc += float(((logit > 0) == (y > 0.5)).float().mean()); run_n += 1
            if time.time() - tl >= PRINT_S:
                tl = time.time()
                el = tl - t0
                rate = step * BATCH / el
                left = min(cap_s - el, (max_steps - step) * BATCH / rate)
                mem = torch.cuda.max_memory_allocated() / 2**30 if amp else 0
                log(f"{tag}: step {step} epoch {step / spe:.2f}/{MAX_EPOCHS}  loss {run_loss / max(run_n, 1):.4f}  train acc {run_acc / max(run_n, 1):.3f}  "
                    f"{rate:.0f} pairs/s  GPU peak {mem:.1f} GB  elapsed {el:.0f}s  ~{left:.0f}s left in this split")
                if not math.isfinite(run_loss):
                    raise RuntimeError("loss is not finite")
                last = (run_loss / max(run_n, 1), run_acc / max(run_n, 1))
                run_loss, run_acc, run_n = 0.0, 0.0, 0
    el = time.time() - t0
    if run_n:
        last = (run_loss / run_n, run_acc / run_n)
    return {"pairs": n, "steps": step, "epochs": step / spe, "seconds": el, "pairs_per_s": step * BATCH / max(el, 1e-9), "stop": stop,
            "last_loss": last[0], "last_train_acc": last[1]}


# ------------------------------------------------------------------------------------------------------- evaluation
@torch.no_grad()
def embed(model, frames, a, b):
    """Embeddings of frames a:b with the fixed centre crop."""
    out = []
    for i in range(a, b, 256):
        x = std_crop(frames[i:min(b, i + 256), C0:C0 + CROP, C0:C0 + CROP])
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV.type == "cuda"):
            out.append(model.enc(x).float())
    return torch.cat(out)


@torch.no_grad()
def eval_volume(model, frames, ix, v, split):
    model.eval()
    t = env.table(v)
    m = ix[f"map_{v}"]
    k = int(v[-2:])
    a, b = int(ix["start"][k - 1]), int(ix["start"][k])
    Em = embed(model, frames, a, b)
    lv = t.F[:, L.LV].astype(float)

    def P(ra, rb, d):
        ea, eb = Em[torch.from_numpy(m[ra] - a).long().to(DEV)], Em[torch.from_numpy(m[rb] - a).long().to(DEV)]
        return torch.sigmoid(model.cmp(ea, eb, torch.from_numpy(np.asarray(d, np.float32)).to(DEV))).cpu().numpy()

    def acc(ra, rb, d, y):
        if len(ra) == 0:
            return float("nan"), float("nan"), 0
        return float(((P(ra, rb, d) > 0.5) == y).mean()), float(((lv[rb] > lv[ra]) == y).mean()), int(len(ra))

    r = {"vol": v, "split": split}
    # (a) adjacent axis pairs with A within Chebyshev 1 of the optimum
    g1 = np.array([[i, j, q] for i in (-1, 0, 1) for j in (-1, 0, 1) for q in (-1, 0, 1)])
    RA, RB, D, Y = [], [], [], []
    for ax in range(3):
        for sg in (1, -1):
            d = sg * E[ax]
            RA.append(t.rows(g1)); RB.append(t.rows(g1 + d)); D.append(np.tile(d, (27, 1))); Y.append(np.abs(g1 + d).sum(1) < np.abs(g1).sum(1))
    r["near_cnn"], r["near_lv"], r["near_n"] = acc(np.concatenate(RA), np.concatenate(RB), np.vstack(D), np.concatenate(Y))
    # (b) the optimum against its six neighbours
    r0 = t.rows(np.zeros((6, 3), int))
    d6 = D24[:6]
    rn = t.rows(d6)
    p_out, p_in = P(r0, rn, d6), P(rn, r0, -d6)
    r["opt_kept_cnn"], r["nbr_to_opt_cnn"] = bool((p_out < 0.5).all()), int((p_in > 0.5).sum())
    r["opt_out_wrong_cnn"] = int((p_out >= 0.5).sum())
    r["opt_kept_lv"], r["nbr_to_opt_lv"] = bool((lv[rn] < lv[r0]).all()), int((lv[r0] > lv[rn]).sum())
    r["p_out"], r["p_in"] = p_out.tolist(), p_in.tolist()
    # (c) all 24-move pairs, and the same-Chebyshev-shell subset (control for acquisition-order drift)
    Pv = vol_pairs(v, ix)
    y = Pv["y"] > 0.5
    r["all_cnn"], r["all_lv"], r["all_n"] = acc(Pv["ra"], Pv["rb"], Pv["d"], y)
    same = np.abs(t.off[Pv["ra"]]).max(1) == np.abs(t.off[Pv["rb"]]).max(1)
    r["shell_cnn"], r["shell_lv"], r["shell_n"] = acc(Pv["ra"][same], Pv["rb"][same], Pv["d"][same], y[same])
    # (d) table for the replay harness: P(axis neighbour at +1 / -1 is closer than this row)
    pp = np.full((len(t.off), 3, 2), np.nan, np.float32)
    rec = np.flatnonzero(t.recorded)
    for ax in range(3):
        for si, sg in enumerate((1, -1)):
            rb = t.rows(t.off[rec] + sg * E[ax])
            ok = rb >= 0
            ok[ok] &= t.recorded[rb[ok]]
            pp[rec[ok], ax, si] = P(rec[ok], rb[ok], np.tile(sg * E[ax], (ok.sum(), 1)))
    np.savez(OUT / f"crit_{split}_{v}.npz", pp_cnn=pp)
    return r


# ----------------------------------------------------------------------------------------------------------- report
def pool(rows, key, nkey):
    n = sum(r[nkey] for r in rows)
    return sum(r[key] * r[nkey] for r in rows if r[nkey]) / n if n else float("nan")


def write_report(results, pending, note=""):
    done = list(results)
    body = ("A small convolutional network (about 1 million weights) is shown the same 256x256 window of two frames, A and a nearby frame B, "
            "plus the move between them, and answers one question: is B closer to the optimum than A? Each window is rescaled to zero mean and unit "
            "variance on its own, so absolute brightness and gain cannot be used. Nothing else is an input: no magnification, no volume identity, "
            "no absolute position. Only recorded frames are used. Training pairs: A within 3 steps of the optimum on every axis, B one step away on "
            "an axis, one step on two axes, or two steps on an axis; pairs at equal distance are dropped. All numbers below are on volumes the network "
            "never saw, using the weights at the end of training (no selection on the held-out data).\n\n")
    if SMOKE:
        body += "**SMOKE TEST: 2 minutes of training on one split. The numbers only prove the code runs.**\n\n"
    body += (f"**Status:** {len(done)} of {len(done) + len(pending)} splits finished"
             + (f" ({', '.join(done)})" if done else "") + (f"; not finished: {', '.join(pending)}" if pending else "") + f". {note}\n\n")
    if not done:
        return body
    body += "The first table shows how much training each split got (each split has a hard time cap).\n\n"
    body += L.md_table(["Split", "Held-out volumes", "Training pairs", "Passes over the training pairs", "Training minutes", "Pairs per second", "Stopped by", "Training accuracy at the end"],
                       [[s, ", ".join(R["val"]) if len(R["val"]) <= 3 else f"{len(R['val'])} volumes", R["train"]["pairs"], f"{R['train']['epochs']:.1f}",
                         f"{R['train']['seconds'] / 60:.1f}", f"{R['train']['pairs_per_s']:.0f}", R["train"]["stop"], L.pct(R["train"]["last_train_acc"])] for s, R in results.items()])
    sp = np.mean([R["train"]["pairs_per_s"] for R in results.values()])
    body += f"\nMeasured training speed: about {sp:.0f} image pairs per second on the RTX 4070 laptop GPU (mixed precision, frames held in main memory).\n\n"
    body += ("The next table compares the network with the plain sharpness score (log normalised variance: pick the sharper frame) on held-out volumes. "
             "\"Near the optimum\" means adjacent pairs along one axis where A is at most one step from the optimum on every axis (162 pairs per volume). "
             "\"Same shell\" means pairs whose two frames are equally far from the optimum on their worst axis but differ in total distance.\n\n")
    rows = []
    for s, R in results.items():
        pv = list(R["per_volume"].values())
        nv = len(pv)
        rows.append([s, nv, L.pct(pool(pv, "near_cnn", "near_n")), L.pct(pool(pv, "near_lv", "near_n")), L.pct(pool(pv, "all_cnn", "all_n")), L.pct(pool(pv, "all_lv", "all_n")),
                     L.pct(pool(pv, "shell_cnn", "shell_n")), L.pct(pool(pv, "shell_lv", "shell_n")),
                     f"{sum(r['opt_kept_cnn'] for r in pv)} of {nv}", f"{sum(r['opt_kept_lv'] for r in pv)} of {nv}"])
    body += L.md_table(["Split", "Held-out volumes", "Near the optimum: network", "Near the optimum: sharpness", "All pairs: network", "All pairs: sharpness",
                        "Same shell: network", "Same shell: sharpness", "Optimum beats all 6 neighbours: network", "Optimum beats all 6 neighbours: sharpness"], rows)
    body += ("\nHow to read it: 50% is a coin flip. If the network is well above the sharpness score on a split, raw pixels carry information that the "
             "sharpness score misses there. The last two columns are what a controller needs to stop correctly: at the optimum, none of the six neighbours "
             "may look closer.\n\n")
    body += ("The last table gives the same numbers per held-out volume. \"Neighbours that point back\" counts how many of the six neighbours of the optimum "
             "correctly say the optimum is closer.\n\n")
    rows = []
    for s, R in results.items():
        for v, r in R["per_volume"].items():
            rows.append([s, v + (" (weak)" if v in L.WEAK8 else ""), L.pct(r["near_cnn"]), L.pct(r["near_lv"]), L.pct(r["shell_cnn"]), L.pct(r["shell_lv"]),
                         "yes" if r["opt_kept_cnn"] else f"no ({r['opt_out_wrong_cnn']} of 6 neighbours look closer)", "yes" if r["opt_kept_lv"] else "no",
                         f"{r['nbr_to_opt_cnn']} of 6", f"{r['nbr_to_opt_lv']} of 6"])
    body += L.md_table(["Split", "Volume", "Near the optimum: network", "Near the optimum: sharpness", "Same shell: network", "Same shell: sharpness",
                        "Optimum beats all 6 neighbours: network", "Optimum beats all 6 neighbours: sharpness", "Neighbours that point back: network", "Neighbours that point back: sharpness"], rows)
    body += ("\nSplits named `lso_` hold out every volume recorded on one day (`lso_08-27` holds out vol_16 and vol_17 together, the two volumes where the "
             "sharpness score rises away from the optimum); splits named `cv5_` are the benchmark's own folds, where a same-day sibling of a held-out volume can be in training. "
             "Splits named `xp_` are the cross-protocol control: `xp_raster` trains only on vol_01 to vol_13 (recorded in raster order) and is tested on vol_14 to vol_40 (recorded from the optimum outward); `xp_shell` is the reverse. "
             "A network trained in `xp_raster` cannot have learned \"recorded earlier means closer\", because that is not true in its training volumes. "
             "Splits named `ob_` are order-blind: the same held-out volumes as the split named after the prefix, but in the shell-ordered training volumes only pairs inside one acquisition shell are used, where recording order says nothing about distance.\n\n"
             "**Caveats.** (1) Standardising each window removes brightness and gain, but not everything that changes with acquisition time: the noise "
             "level or a slow contrast change could still differ between frames taken early and late, and in vol_14 to vol_40 the frames were taken "
             "from the optimum outward. The network could in principle read that instead of focus. The \"same shell\" columns are the only control here: "
             "those pairs compare frames from the same acquisition shell, so a high score there cannot come from shell order alone (order within a shell is not controlled). "
             "(2) Each split is trained once with one random seed and a hard time cap, so differences of a few points between splits are not meaningful. "
             "(3) Training windows are turned by 180 degrees at random, not mirrored: mirroring would reverse the direction of astigmatism streaks relative to the move d. "
             "(4) This section measures pair decisions only. Whether they raise end-to-end success is tested where the saved tables "
             f"(`out/{JOB}/crit_<split>_<volume>.npz`, key `pp_cnn`) are replayed in a controller.\n")
    return body


QUIRKS = None      # set to a Markdown string if a new dataset quirk is noticed; nothing new was found while building this job


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.benchmark = False      # benchmark mode cost a 57 s first step and 4 GB of extra peak memory here
    torch.set_num_threads(2)
    log(f"device {DEV}" + (f" ({torch.cuda.get_device_name(0)})" if DEV.type == "cuda" else "") + f", torch {torch.__version__}, smoke {SMOKE}")
    lso = {n: (tr, va) for n, tr, va in L.splits("lso")}
    cv5 = {n: (tr, va) for n, tr, va in L.splits("cv5")}
    plan = [("lso_08-27", *lso["08-27"]), ("cv5_f0", *cv5["f0"]), ("lso_08-24", *lso["08-24"])] + [(f"cv5_f{i}", *cv5[f"f{i}"]) for i in range(1, 5)]
    if "--all-lso" in sys.argv:                 # second run (finished splits are skipped below): the two quirk controls first, then more held-out days
        xp = {n: (tr, va) for n, tr, va in L.splits("xp")}
        plan += [("xp_raster", *xp["raster"]), ("ob_lso_08-24", *lso["08-24"]), ("ob_lso_08-27", *lso["08-27"]), ("ob_cv5_f0", *cv5["f0"])]
        plan += [(f"lso_{d}", *lso[d]) for d in ("10-31", "10-08", "10-29")]
    if SMOKE:
        plan = plan[:1]
    log(f"plan: {len(plan)} splits, up to {TRAIN_CAP_MIN:.0f} min training each, script cap {TOTAL_CAP_MIN:.0f} min -> at most about "
        f"{min(TOTAL_CAP_MIN, len(plan) * (TRAIN_CAP_MIN + EVAL_RESERVE_MIN)):.0f} min in total")
    frames, ix = load_frames()
    results, skipped = {}, []
    import json
    for si, (name, tr, va) in enumerate(plan):
        f = OUT / f"res_{name}.json"
        if f.exists():
            results[name] = json.loads(f.read_text())
            log(f"split {si + 1}/{len(plan)} {name}: result file exists, skipped")
            continue
        left_min = TOTAL_CAP_MIN - (time.time() - T0) / 60
        if left_min < EVAL_RESERVE_MIN + 5:
            skipped += [p[0] for p in plan[si:] if not (OUT / f"res_{p[0]}.json").exists()]
            log(f"script time cap: {left_min:.1f} min left, skipping {skipped}")
            break
        cap_s = 60 * min(TRAIN_CAP_MIN, left_min - EVAL_RESERVE_MIN)
        log(f"split {si + 1}/{len(plan)} {name}: hold out {va}; script elapsed {(time.time() - T0) / 60:.1f} min, {left_min:.1f} min left")
        torch.manual_seed(si)
        np.random.seed(si)
        t1 = time.time()
        parts = [vol_pairs(v, ix, ob=name.startswith("ob_")) for v in tr]
        P = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        model = Net().to(DEV)
        if si == 0:
            log(f"network weights: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} million; positive share of training labels {P['y'].mean():.3f}")
        info = train(model, P, frames, cap_s, name)
        per = {}
        pr = L.Prog(len(va), f"{JOB} eval {name}")
        for v in va:
            per[v] = eval_volume(model, frames, ix, v, name)
            r = per[v]
            pr.tick(f"{v}: near-optimum network {r['near_cnn']:.3f} vs sharpness {r['near_lv']:.3f}; same shell {r['shell_cnn']:.3f} vs {r['shell_lv']:.3f}; "
                    f"optimum kept network {r['opt_kept_cnn']} sharpness {r['opt_kept_lv']}")
        torch.save(model.state_dict(), OUT / f"model_{name}.pt")
        results[name] = {"split": name, "train_vols": tr, "val": va, "train": info, "per_volume": per, "minutes": (time.time() - t1) / 60}
        L.save_json(JOB, f"res_{name}.json", results[name])
        pending = [p[0] for p in plan if p[0] not in results]
        L.write_section(JOB, 6, TITLE, write_report(results, pending), quirks=QUIRKS)
        L.save_json(JOB, "summary.json", {"finished": list(results), "pending": pending, "results": results})
        log(f"split {name} done in {(time.time() - t1) / 60:.1f} min ({info['pairs_per_s']:.0f} pairs/s, {info['epochs']:.1f} epochs, stopped by {info['stop']}); "
            f"{len(pending)} splits left, about {len(pending) * (TRAIN_CAP_MIN + 1):.0f} min at most")
        del model
    pending = [p[0] for p in plan if p[0] not in results]
    note = f"Splits skipped because the script's {TOTAL_CAP_MIN:.0f}-minute cap was reached: {', '.join(skipped)}." if skipped else ""
    L.write_section(JOB, 6, TITLE, write_report(results, pending, note), quirks=QUIRKS)
    L.save_json(JOB, "summary.json", {"finished": list(results), "pending": pending, "results": results})
    log(f"finished: {len(results)} splits done, {len(pending)} not done, total {(time.time() - T0) / 60:.1f} min")


if __name__ == "__main__":
    main()
