"""Combined search, played live: every image is chosen by the search itself.  Runs on FASTGym (recorded grid) and on DeepFocus (recorded images per field of view).

Rules, fixed before any run:
  images 1-3  start, focus +2 steps, focus -2 steps
  images 4-6  Bayesian steps: image the setting most likely to be sharper than the sharpest so far (no stopping yet)
  jump        the blur formula is fitted afresh to every recorded image so far; image the per-knob median of its cloud of possible best settings
              (FASTGym: rounded to the grid, skipped if already imaged or refused.  DeepFocus: the nearest recorded setting not yet imaged)
  finish      Bayesian steps until no candidate has more than a 10% chance of being sharper, or the limit of 25 (keeping one image to go back)
Controls in the same run: "bayes" = Bayesian steps straight after image 3 (with stopping); "bayes6" = images 1-6 as above, no jump, then the same finish.
Candidates: FASTGym the 26 settings around the sharpest image; DeepFocus every recorded setting of that field (as in the earlier DeepFocus test).
A setting that was never recorded is refused and costs an image.  Sharpness = log lmin, brightness left in (raw) or divided out (corrected).
Nothing is learned from any sample; the search isn't told grid size, edges or distance to the answer.  The formula runs on the GPU when there is one.
    python local/combined.py fastgym|deepfocus raw|corrected [--per N]   -> outputs/combined/<set>_<signal>.json"""
import itertools, json, math, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from concurrent.futures import ProcessPoolExecutor

LIMIT, BATCH, WORKERS = 25, 48, 6
GAP = float(os.environ.get("GP_GAP", ".1")); GPS = float(os.environ.get("GP_SCALE", "1"))   # stop threshold and the Bayesian step's idea of one step (for calibration runs only)
AROUND = [q for q in itertools.product((-1, 0, 1), repeat=3) if any(q)]
U = np.array([2500., 625., 625.])                                            # DeepFocus: one step = 2.5 um of focus, 0.625 stigmator units (set by hand earlier)
_C = {}


def env(kind, sig):
    """Cached per process: everything one search needs, recorded images only."""
    if (kind, sig) in _C: return _C[kind, sig]
    if kind == "fastgym":
        from probe_jump import load; from probe_jump_finish import sharp
        e = dict(S=sharp(sig), D=load("outputs/probe_jump/spectra.npz"))
    else:
        z = np.load(os.environ.get("DF_SPECTRA", "outputs/deepfocus_jump/spectra.npz")); x = z["x"][:, 0].astype(np.float64)
        e = dict(series=z["series"], at=z["at"].astype(float), kind=z["kind"], x=x, y=x[:, 98] - (2 * x[:, 97] if sig == "corrected" else 0))
    _C[kind, sig] = e; return e


def starts(kind, sig, per):
    e = env(kind, sig); out, cnt = [], {}
    if kind == "fastgym":
        import csv
        for r in csv.DictReader(open("outputs/fixed_starts_inner.csv", encoding="utf-8")):
            v = int(r["volume_id"][-2:]); h = max(o[0] for o in e["D"][v][0])
            if per and cnt.get(v, 0) >= per: continue
            cnt[v] = cnt.get(v, 0) + 1; out.append((v, tuple(int(r[k]) - h for k in ("iz", "ix", "iy"))))
    else:
        import deepfocus_jump as J
        only = [q for q in os.environ.get("DF_ONLY", "").split(",") if q]
        for t, o, r in J.rows():
            if only and t.split("/")[0] not in only: continue
            if per and cnt.get(t, 0) >= per: continue
            cnt[t] = cnt.get(t, 0) + 1; out.append((t, tuple(o), [int(i) for i in r[:3]]))
    return out


class Play:
    """One search: images taken so far, in the search's own coordinates (steps from the start)."""
    def __init__(s, kind, sig, start):
        s.kind, s.sig, s.e = kind, sig, env(kind, sig); s.seen, s.bad, s.last, s.n, s.log = {}, set(), None, 0, []
        if kind == "fastgym":
            s.v, s.st = start; s.cand = None
            for x in ((0, 0, 0), (2, 0, 0), (-2, 0, 0)): s.image(x)
        else:
            t, o, tri = start; e = s.e; u = np.flatnonzero((e["series"] == t) & (e["kind"] < 2)); s.u = u
            s.P = (e["at"][u, :3] + np.c_[e["at"][u, 3], np.zeros((len(u), 2))]) / U; s.foc = int(np.flatnonzero(e["kind"][u] == 1)[0])
            where = {int(g): i for i, g in enumerate(u)}; s.zero = s.P[where[tri[0]]]
            for g in tri: s.image(where[g])

    def __getstate__(s): d = dict(s.__dict__); d.pop("e", None); return d       # the data set stays in each process, not in every search

    def __setstate__(s, d): s.__dict__.update(d); s.e = env(s.kind, s.sig)

    def pos(s, x): return np.array(x, float) if s.kind == "fastgym" else s.P[x] - s.zero

    def image(s, x):
        s.n += 1; s.last = x; s.log.append(x if s.kind == "fastgym" else int(x))
        if s.kind == "fastgym":
            y = s.e["S"][s.v].get(tuple(int(a + b) for a, b in zip(s.st, x)))
            if y is None: s.bad.add(x); return
        else: y = float(s.e["y"][s.u[x]])
        s.seen[x] = y

    def best(s): return max(s.seen, key=s.seen.get)

    def step(s):
        """The candidate most likely to be sharper than the sharpest image so far, and that chance."""
        from probe_jump_bayes import beat
        b = s.best()
        if s.kind == "fastgym": C = [c for c in (tuple(int(p + q) for p, q in zip(b, d)) for d in AROUND) if c not in s.seen and c not in s.bad]
        else: C = [i for i in range(len(s.P)) if i not in s.seen]
        if not C: return None, 0.
        X = list(s.seen); pr = beat(np.array([s.pos(x) for x in X]) / GPS, np.array([s.seen[x] for x in X]), np.array([s.pos(c) for c in C]) / GPS, s.seen[b]); i = int(np.argmax(pr)); return C[i], float(pr[i])

    def finish(s):
        while s.n + 2 <= LIMIT:
            x, p = s.step()
            if x is None or p < GAP: break
            s.image(x)
        b = s.best(); n = s.n + (b != s.last)
        right = (tuple(int(a + c) for a, c in zip(s.st, b)) == (0, 0, 0)) if s.kind == "fastgym" else b == s.foc
        far = max(abs(a + c) for a, c in zip(s.st, b)) if s.kind == "fastgym" else float(np.abs(s.P[b]).max())
        return dict(right=bool(right), images=int(n), far=float(far), trail=[list(map(int, x)) if s.kind == "fastgym" else x for x in s.log])

    def spectra(s):
        """Positions and spectra of every recorded image so far, for the blur formula."""
        X = list(s.seen); pos = np.array([s.pos(x) for x in X], np.float32)
        if s.kind == "fastgym":
            look, pol, ln, lm = s.e["D"][s.v]; r = [look[tuple(int(a + b) for a, b in zip(s.st, x))] for x in X]; return pos, pol[r].astype(np.float64), ln[r].astype(np.float64), lm[r].astype(np.float64)
        r = s.u[X]; x = s.e["x"][r]; return pos, x[:, :96], x[:, 96], x[:, 97] - math.log(255.)  # log(mean/255), as in the FASTGym file


def phase_a(a):
    """Bayesian-only control in full, and images 1-6 of the other two."""
    kind, sig, start = a; c = Play(kind, sig, start); one = c.finish()
    p = Play(kind, sig, start)
    for _ in range(3):
        x, _ = p.step()
        if x is None: break
        p.image(x)
    return one, p


def formula(plays, sig, seed):
    """Blur formula on the GPU: per-knob median of the cloud of possible best settings, in steps from the start."""
    import torch; from probe_jump import Search, CFG
    dev = "cuda" if torch.cuda.is_available() else "cpu"; L = max(len(p.seen) for p in plays); c = dict(CFG, seed=seed, limit=L)
    s = Search({0: ({}, None, None, None)}, [(0, (0, 0, 0))] * len(plays), sig, c, dev); s.R = None
    for b, p in enumerate(plays):
        pos, pol, ln, lm = p.spectra(); snr = np.exp(pol) - 1; y = np.log(np.maximum(snr, .05)) + ln[:, None] - (2 * lm[:, None] if sig == "corrected" else 0); m = len(pos)
        s.pos[b, :m] = torch.tensor(pos, device=dev); s.Y[b, :m] = torch.tensor(y, dtype=torch.float32, device=dev)
        s.V[b, :m] = torch.tensor(np.where(snr > c["snr"], c["floor"] ** 2 + (.5 / np.maximum(snr, .05)) ** 2, 1e9), dtype=torch.float32, device=dev)
    s.th = s.draw(c["first"]); E0 = None
    for n in range(min(3, L), L + 1):                      # images added one at a time, in the order taken, as in the original search
        s.n = n; E1 = s.evidence()
        if E0 is not None: o = E0[0].shape[-1]; H = torch.zeros_like(E1[0]); H[:, :o, :o] = E0[0]; h = torch.zeros_like(E1[1]); h[:, :o] = E0[1]; E0 = (H, h)
        s.update(E0, E1); E0 = E1
    med = s.th[..., :3].median(1).values.cpu().numpy()
    cell = torch.round(s.th[..., :3] + c["slack"] * torch.randn(s.th[..., :3].shape, device=dev, generator=s.g)).long().cpu().numpy(); top = []   # the search's own favourite: most likely grid cell
    for b in range(len(plays)): q, k = np.unique(cell[b], axis=0, return_counts=True); top.append(q[np.argmax(k)])
    return np.stack([med, np.array(top, float)], 1)                                                                    # search, (median, most likely), knob


def phase_b(a):
    """Bayesian-to-6 control, then each jump arm: image the formula's answer, then the Bayesian finish."""
    import copy
    p, targets = a; six = copy.deepcopy(p).finish(); outs = []
    for target in targets:
        q = copy.deepcopy(p); jumped = None
        if q.kind == "fastgym":
            t = tuple(int(round(v)) for v in target)
            if t not in q.seen and t not in q.bad: q.image(t); jumped = t
        else:
            C = [i for i in range(len(q.P)) if i not in q.seen]; jumped = C[int(np.argmin(((q.P[C] - (q.zero + target)) ** 2).sum(1)))]; q.image(jumped)
        hit = jumped is not None and jumped in q.seen and ((tuple(int(a + c) for a, c in zip(q.st, jumped)) == (0, 0, 0)) if q.kind == "fastgym" else jumped == q.foc)
        out = q.finish(); out.update(jumped=jumped is not None, jump_hit=bool(hit), guess=[round(float(v), 2) for v in target]); outs.append(out)
    return six, outs


def main():
    a = sys.argv[1:]; kind, sig = a[0], a[1]; per = int(a[a.index("--per") + 1]) if "--per" in a else 0
    os.makedirs("outputs/combined", exist_ok=True); dst = f"outputs/combined/{kind}{os.environ.get('DF_TAG', '')}_{sig}{'_per%d' % per if per else ''}.json"
    S = starts(kind, sig, per); t0 = time.time(); print(len(S), kind, "starts,", sig, flush=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        A = list(pool.map(phase_a, [(kind, sig, x) for x in S], chunksize=8)); print(f"Bayesian control and images 1-6 done, {time.time()-t0:.0f}s", flush=True)
        G = []
        for i in range(0, len(A), BATCH):
            G.append(formula([p for _, p in A[i:i + BATCH]], sig, 1 + i)); print(f"  formula {min(i + BATCH, len(A))}/{len(A)}, {time.time()-t0:.0f}s", flush=True)
        G = np.concatenate(G); B = list(pool.map(phase_b, [(p, g) for (_, p), g in zip(A, G)], chunksize=8))
    rows = [dict(sample=x[0], start=list(x[1]), bayes=one, bayes6=six, jump=j[0], jump_top=j[1]) for x, (one, _), (six, j) in zip(S, A, B)]
    json.dump(rows, open(dst, "w")); print(f"saved {dst}, {time.time()-t0:.0f}s", flush=True); report(dst)


def report(dst):
    rows = json.load(open(dst)); keys = sorted({r["sample"] for r in rows}, key=str); f = lambda m: f"{m[:,0].mean():5.1f} ± {m[:,0].std(ddof=1):4.1f}% in {m[:,1].mean():4.1f} ± {m[:,1].std(ddof=1):3.1f} images"
    for arm in ("bayes", "bayes6", "jump", "jump_top"):
        m = np.array([[100 * np.mean([r[arm]["right"] for r in rows if r["sample"] == k]), np.mean([r[arm]["images"] for r in rows if r["sample"] == k])] for k in keys]); print(f"  {arm:7s} {f(m)}")
    for a in ("jump", "jump_top"): print(f"  {a}: jump made in {100*np.mean([r[a]['jumped'] for r in rows]):.0f}% of searches, lands on the answer in {100*np.mean([r[a]['jump_hit'] for r in rows]):.1f}%")


if __name__ == "__main__":
    main()
