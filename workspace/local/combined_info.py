"""Step 4 of the overnight plan: let the blur formula choose images 4-6 for information (the original probe-and-jump rule), then jump, then the Bayesian finish.
Rules, fixed before any run:
  images 1-3  start, focus +2, focus -2 (as before)
  images 4-6  the original search's rule, unchanged: if its cloud is narrow (spread <= 1.5 steps) and its favourite isn't imaged yet, image the favourite;
              otherwise image the candidate expected to settle most about where the best setting is.
              FASTGym candidates: grid settings within 2 steps of the clearest image (after any refusal, within one step of something imaged).
              DeepFocus candidates: every recorded image of that field not yet imaged.
  jump        after image 6, the formula's most likely setting (FASTGym: that grid cell, skipped if imaged or refused; DeepFocus: nearest recorded image not yet imaged)
  finish      Bayesian steps as in combined.py (stop below 10%, limit 25)
Control in the same run: the same 6 images, no jump, then the Bayesian finish.
    python local/combined_info.py fastgym|deepfocus raw|corrected [--per N]   -> outputs/combined/info_<set>_<signal>.json"""
import copy, json, math, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import combined as C

BATCH = 48


def fill(s, b, p):
    """Copy every recorded image of search b into the formula's slots, in the order taken."""
    import torch
    pos, pol, ln, lm = p.spectra(); snr = np.exp(pol) - 1; y = np.log(np.maximum(snr, .05)) + ln[:, None] - (2 * lm[:, None] if p.sig == "corrected" else 0); m = len(pos); c = s.c
    s.pos[b, :m] = torch.tensor(pos, device=s.dev); s.Y[b, :m] = torch.tensor(y, dtype=torch.float32, device=s.dev)
    s.V[b, :m] = torch.tensor(np.where(snr > c["snr"], c["floor"] ** 2 + (.5 / np.maximum(snr, .05)) ** 2, 1e9), dtype=torch.float32, device=s.dev)


def scores(s, bel, act, X):
    """probe_jump.Search.best_probe's information score, for given candidate positions X (B, M, 3) instead of a fixed grid."""
    import torch
    P = 768; th = s.th[:, torch.randperm(s.N, device=s.dev, generator=s.g)[:P]]; cell = torch.round(th[..., :3]); G = 10; lab = torch.full((s.B, P), G, device=s.dev)
    for b in act:
        for k, q in enumerate(bel[b][0][:G]): lab[b][(cell[b] == torch.tensor(q, dtype=torch.float32, device=s.dev)).all(-1)] = k
    c = s.blur(th, X).transpose(1, 2).clamp(-3e3, 3e3)
    n = torch.tensor([len(q) for q in s.seen], device=s.dev).clamp_min(1); w = 1 / (1 / (s.S / n[:, None]).clamp_min(1e-9) + 1 / s.S); XX = torch.einsum("bf,fa,fc->bac", w, s.X, s.X); xg = torch.einsum("bf,fa->ba", w, s.X); XX = XX - xg[..., None] * xg[:, None] / (w.sum(1) + 1 / s.c["gain"] ** 2)[:, None, None]
    near = torch.linalg.inv(XX + 1e-9 * torch.eye(3, device=s.dev))[:, None]
    def ent(W): w = W[:, None, :, None]; t = w.sum(2, keepdim=True).clamp_min(1e-9); mu = (w * c).sum(2, keepdim=True) / t; e = (c - mu) * (w / t).sqrt(); Cv = e.transpose(-1, -2) @ e; loss = .3 * (mu[..., 0, 0].abs() + 1); return .5 * torch.linalg.slogdet(Cv + near + torch.diag_embed(torch.stack([loss ** 2] * 3, -1)) * .1)[1]
    sc = ent(torch.ones(s.B, P, device=s.dev))
    for k in range(G + 1): m = (lab == k).float(); sc = sc - m.mean(1)[:, None] * ent(m)
    return sc.cpu().numpy()


def six(plays, sig, seed):
    """Images 4-6 by the original rule, all searches of the batch together; returns (most likely, median) after image 6, in steps from the start."""
    import torch; from probe_jump import Search, CFG
    dev = "cuda" if torch.cuda.is_available() else "cpu"; B = len(plays); c = dict(CFG, seed=seed, limit=8); held = set()
    s = Search({0: ({}, None, None, None)}, [(0, (0, 0, 0))] * B, sig, c, dev); s.R = None; s.th = s.draw(c["first"]); E0 = None; fg = plays[0].kind == "fastgym"
    r = c["reach"]; grid = np.stack(np.meshgrid(*[np.arange(-r, r + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    while True:
        for b, p in enumerate(plays): fill(s, b, p)
        s.seen = [{x: j for j, x in enumerate(p.seen)} for p in plays]; s.n = max(len(p.seen) for p in plays); E1 = s.evidence()
        if E0 is not None: o = E0[0].shape[-1]; H = torch.zeros_like(E1[0]); H[:, :o, :o] = E0[0]; h = torch.zeros_like(E1[1]); h[:, :o] = E0[1]; E0 = (H, h)
        s.update(E0, E1); E0 = E1; bel = s.belief(); act = [b for b, p in enumerate(plays) if p.n < 6 and b not in held]
        if not act: break
        want, ask = [], {}
        for b in act:
            p = plays[b]; cells, pr, sd = bel[b]; top = cells[0]
            if fg: ok = top not in p.seen and top not in p.bad
            else: cand = [i for i in range(len(p.P)) if i not in p.seen]; near = cand[int(np.argmin(((p.P[cand] - p.zero - np.array(top)) ** 2).sum(1)))]; ok = True; top = near
            if ok and sd <= c["spread"]: ask[b] = top
            else: want.append(b)
        if want:
            if fg:
                bl = s.blur(s.th[:, ::8], s.pos[:, :s.n])[..., 0]; bl = bl / bl.mean(2, keepdim=True); have = torch.arange(s.n, device=dev)[None] < torch.tensor([len(p.seen) for p in plays], device=dev)[:, None]
                i = torch.where(have, bl.mean(1), torch.full_like(bl[:, 0], 1e9)).argmin(1).cpu().numpy(); ctr = [list(p.seen)[min(int(i[b]), len(p.seen) - 1)] for b, p in enumerate(plays)]
                X = np.stack([np.array(ctr[b]) + grid for b in range(B)]).astype(np.float32); opts = [[tuple(int(v) for v in x) for x in X[b]] for b in range(B)]
            else:
                M = max(len(p.P) for p in plays); opts = [[i for i in range(len(p.P))] + [0] * (M - len(p.P)) for p in plays]; X = np.stack([np.array([p.P[i] - p.zero for i in opts[b]]) for b, p in enumerate(plays)]).astype(np.float32)
            sc = scores(s, bel, want, torch.tensor(X, device=dev))
            for b in want:
                p = plays[b]
                for j in np.argsort(-sc[b]):
                    x = opts[b][j]
                    if x in p.seen or (fg and x in p.bad): continue
                    if fg and p.bad and min(max(abs(u - v) for u, v in zip(x, y)) for y in p.seen) > 1: continue
                    ask[b] = x; break
        for b, x in ask.items(): plays[b].image(x)
        for b in act:
            if b not in ask: held.add(b)                                                                             # nothing left to ask: hand over now
    med = s.th[..., :3].median(1).values.cpu().numpy(); top = np.array([bel[b][0][0] for b in range(B)], float); return np.stack([top, med], 1)


def first3(a): kind, sig, x = a; return C.Play(kind, sig, x)


def finish(a):
    p, (top, _) = a; ctl = copy.deepcopy(p).finish(); q = copy.deepcopy(p); jumped = None
    if q.kind == "fastgym":
        t = tuple(int(round(v)) for v in top)
        if t not in q.seen and t not in q.bad: q.image(t); jumped = t
    else:
        cand = [i for i in range(len(q.P)) if i not in q.seen]; jumped = cand[int(np.argmin(((q.P[cand] - (q.zero + top)) ** 2).sum(1)))]; q.image(jumped)
    hit = jumped is not None and jumped in q.seen and ((tuple(int(a + c) for a, c in zip(q.st, jumped)) == (0, 0, 0)) if q.kind == "fastgym" else jumped == q.foc)
    out = q.finish(); out.update(jumped=jumped is not None, jump_hit=bool(hit), guess=[round(float(v), 2) for v in top]); return ctl, out


def main():
    a = sys.argv[1:]; kind, sig = a[0], a[1]; per = int(a[a.index("--per") + 1]) if "--per" in a else 0
    dst = f"outputs/combined/info_{kind}{os.environ.get('DF_TAG', '')}_{sig}{'_per%d' % per if per else ''}.json"; S = C.starts(kind, sig, per); t0 = time.time(); print(len(S), kind, "starts,", sig, flush=True)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "5"))) as pool:
        P = list(pool.map(first3, [(kind, sig, x) for x in S], chunksize=16)); G = []
        for i in range(0, len(P), BATCH): G.append(six(P[i:i + BATCH], sig, 1 + i)); print(f"  images 4-6 {min(i + BATCH, len(P))}/{len(P)}, {time.time()-t0:.0f}s", flush=True)
        G = np.concatenate(G); R = list(pool.map(finish, [(p, g) for p, g in zip(P, G)], chunksize=8))
    rows = [dict(sample=x[0], start=list(x[1]), info6=ctl, info_jump=j) for x, (ctl, j) in zip(S, R)]
    json.dump(rows, open(dst, "w")); print(f"saved {dst}, {time.time()-t0:.0f}s", flush=True)
    keys = sorted({r["sample"] for r in rows}, key=str)
    for arm in ("info6", "info_jump"):
        m = np.array([[100 * np.mean([r[arm]["right"] for r in rows if r["sample"] == k]), np.mean([r[arm]["images"] for r in rows if r["sample"] == k])] for k in keys]); print(f"  {arm:9s} {m[:,0].mean():.1f} ± {m[:,0].std(ddof=1):.1f}% in {m[:,1].mean():.1f} ± {m[:,1].std(ddof=1):.1f} images")
    print(f"  jump made in {100*np.mean([r['info_jump']['jumped'] for r in rows]):.0f}%, lands on the answer in {100*np.mean([r['info_jump']['jump_hit'] for r in rows]):.1f}%")


if __name__ == "__main__":
    main()
