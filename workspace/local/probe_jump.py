"""Probe, triangulate, jump, with NO trained model.

    python local/probe_jump.py STARTS.csv OUT.jsonl [--signal raw|corrected] [--per N] [--vols 2,6,..] [--set key=value ...]

Idea (same order of play as the collaborator's v3_clean, but physics + Bayes instead of a trained jump):
  1. image the start and two probes near it
  2. triangulate: which best setting explains how the images' fine detail changed?  The answer is a cloud of possibilities, not one point
  3. still too spread out: take the one probe expected to settle the most.  Otherwise jump to the most likely best setting
  4. add that image and triangulate again; stop when one imaged setting has at least `stop` probability of being the best

The only knowledge used is the textbook blur of an electron beam.  With focus error z and astigmatism (a, b) the log power spectrum drops by
    k^2 * [ z^2 + a^2 + b^2 + 2 z (a cos 2t + b sin 2t) ]        (k = spatial frequency, t = direction)
Unknown, with wide priors, worked out afresh in every search: the best setting (flat prior), blur per step of each knob, stigmator direction and
handedness, and the specimen's own spectrum (removed exactly).  Nothing is learned from any sample.  The search is never told grid size, edges,
distance to the best setting, dates or magnification.  A setting that was never recorded is refused, costs one image, and rules out only itself."""
import csv, json, math, sys, time
import numpy as np, torch

CFG = dict(stop=.5, limit=25, probes="z,-z", jump=.0, spread=1.5, floor=.15, rel=.3, temper=4., gain=.15, parts=4096, first=65536, moves=3, box=15., reach=2, after=1, deep=1.5, snr=4., slack=.25, batch=48, seed=0)
PE = np.geomspace(.01, .5, 13); K = np.sqrt(PE[1:] * PE[:-1]); TH = (np.arange(8) + .5) * np.pi / 8
K2 = np.repeat(K ** 2, 8); BASIS = -K2[:, None] * np.stack([np.ones(96), np.tile(np.cos(2 * TH), 12), np.tile(np.sin(2 * TH), 12)], 1)
PROBES = {"z": (2, 0, 0), "-z": (-2, 0, 0), "s": (0, 2, 2), "x": (0, 2, 0), "y": (0, 0, 2), "zx": (2, 2, 0), "-zy": (-2, 0, 2), "-zs": (-2, 2, 2)}


def load(path):
    """Recorded images only: {sample: (lookup {setting: row}, power above noise (n,96), log noise (n), log brightness (n))}"""
    z = np.load(path); out = {}
    for v in np.unique(z["vol"]):
        m = z["vol"] == v; out[int(v)] = ({tuple(o): i for i, o in enumerate(z["off"][m].tolist())}, z["polar"][m].astype(np.float32), z["lognoise"][m].astype(np.float32), z["logmean"][m].astype(np.float32))
    return out


def pack(src, dst):
    """Make the small data file from the feature tables (drops every simulated image)."""
    vol, off, pol, ln, lm = [], [], [], [], []
    for v in range(1, 41):
        z = np.load(f"{src}/vol_{v:02d}.npz"); o = z["off"].astype(int); r = (abs(o) <= z["half"]).all(1); F = z["F"][r]
        vol.append(np.full(r.sum(), v)); off.append(o[r]); pol.append(F[:, 20:116]); ln.append(F[:, 135] + F[:, 136] - math.log(388 ** 2)); lm.append(np.log(F[:, 134]))
    np.savez_compressed(dst, vol=np.concatenate(vol), off=np.concatenate(off).astype(np.int8), polar=np.concatenate(pol).astype(np.float16), lognoise=np.concatenate(ln).astype(np.float32), logmean=np.concatenate(lm).astype(np.float32))


class Search:
    def __init__(s, data, starts, signal, cfg, dev):
        s.c, s.dev, s.B = cfg, dev, len(starts); s.g = torch.Generator(dev).manual_seed(cfg["seed"]); s.N = cfg["parts"]; s.X = torch.tensor(BASIS, dtype=torch.float32, device=dev)
        s.sets = [data[v][0] for v, _ in starts]; s.st = [np.array(o) for _, o in starts]; L = cfg["limit"]; B = s.B
        s.data = [data[v] for v, _ in starts]; s.signal = signal
        s.pos = torch.zeros(B, L, 3, device=dev); s.Y = torch.zeros(B, L, 96, device=dev); s.V = torch.full((B, L, 96), 1e9, device=dev)
        s.seen = [dict() for _ in range(B)]; s.bad = [set() for _ in range(B)]; s.cost = [0] * B; s.last = [None] * B; s.trail = [[] for _ in range(B)]; s.over = [False] * B

    def look(s, b, x):
        """Image setting x (relative to the start). Refused if it was never recorded."""
        x = tuple(int(q) for q in x); s.cost[b] += 1; i = s.sets[b].get(tuple((s.st[b] + x).tolist()))
        if i is None: s.bad[b].add(x); s.trail[b].append([*x, 0]); return
        j = len(s.seen[b]); s.last[b] = x; s.trail[b].append([*x, 1]); _, pol, ln, lm = s.data[b]
        snr = np.exp(pol[i].astype(np.float64)) - 1; y = np.log(np.maximum(snr, .05)) + ln[i] - (2 * lm[i] if s.signal == "corrected" else 0)
        s.seen[b][x] = j; s.pos[b, j] = torch.tensor(x, dtype=torch.float32); s.Y[b, j] = torch.tensor(y, dtype=torch.float32); s.V[b, j] = torch.tensor(np.where(snr > s.c["snr"], s.c["floor"] ** 2 + (.5 / np.maximum(snr, .05)) ** 2, 1e9), dtype=torch.float32)   # detail lost in noise says nothing

    def evidence(s):
        """Summarise the images as a quadratic in the three blur numbers of each image; specimen spectrum and image gain are integrated out exactly."""
        n = s.n; Y, V = s.Y[:, :n], s.V[:, :n]; top = torch.where(V < 1e8, Y, torch.full_like(Y, -1e9)).max(1, keepdim=True).values; W = 1 / (V + (s.c["rel"] * (top - Y).clamp(0, 8)) ** 2); W = torch.where((V < 1e8) & (top - Y < s.c["deep"]), W, torch.zeros_like(W)) / s.c["temper"]
        S = W.sum(1).clamp_min(1e-9); s.W, s.S = W, S
        Q = torch.diag_embed(W.transpose(1, 2)) - W.transpose(1, 2)[..., None] * W.transpose(1, 2)[..., None, :] / S[..., None, None]         # B F n n
        G = Q.sum(1) + torch.eye(n, device=s.dev) / s.c["gain"] ** 2; M = torch.einsum("bfij,fa->bija", Q, s.X).reshape(s.B, n, 3 * n); y = torch.einsum("bfij,bjf->bfi", Q, Y); r = y.sum(1)
        H = torch.einsum("bfij,fa,fc->biajc", Q, s.X, s.X).reshape(s.B, 3 * n, 3 * n); h = torch.einsum("bfi,fa->bia", y, s.X).reshape(s.B, 3 * n); GM = torch.linalg.solve(G, torch.cat([M, r[..., None]], 2))
        return H - M.transpose(1, 2) @ GM[..., :-1], h - (M.transpose(1, 2) @ GM[..., -1:])[..., 0]

    def blur(s, th, x):
        """Blur numbers of settings x (B,m,3) for each possibility th (B,P,9) -> (B,P,m,3)"""
        d = (x[:, None] - th[:, :, None, :3]) * torch.exp(torch.cat([th[..., 3:4], th[..., 3:4] + th[..., 4:5], th[..., 3:4] + th[..., 5:6]], -1))[:, :, None]
        p = th[..., 6]; q = p + th[..., 8].sign() * math.pi / 2 + th[..., 7]; z = d[..., 0]; a = d[..., 1] * torch.cos(p)[..., None] + d[..., 2] * torch.cos(q)[..., None]; b = d[..., 1] * torch.sin(p)[..., None] + d[..., 2] * torch.sin(q)[..., None]
        return torch.stack([z * z + a * a + b * b, 2 * z * a, 2 * z * b], -1)

    def like(s, th, E):
        H, h = E; n = H.shape[-1] // 3; c = s.blur(th, s.pos[:, :n]).flatten(2); return -.5 * ((c @ H) * c).sum(-1) + (c * h[:, None]).sum(-1)

    def prior(s, th):
        ok = (th[..., :3].abs() < s.c["box"]).all(-1) & (th[..., 3] > math.log(2.)) & (th[..., 3] < math.log(35.))
        return torch.where(ok, -.5 * (th[..., 4] ** 2 + th[..., 5] ** 2) / .5 ** 2 - .5 * (th[..., 7] / .17) ** 2, torch.full_like(th[..., 0], -1e9)) + s.ruled(th)

    def ruled(s, th):
        if s.R is None: return 0.
        c = torch.round(th[..., :3]); return -1e9 * (c[:, :, None] == s.R[:, None]).all(-1).any(-1).float()

    def draw(s, m):
        r = lambda *a: torch.rand(*a, device=s.dev, generator=s.g); n = lambda sd: torch.randn(s.B, m, device=s.dev, generator=s.g) * sd; u = (r(s.B, m, 3) * 2 - 1) * s.c["box"]
        return torch.cat([u, torch.stack([math.log(2.) + r(s.B, m) * math.log(17.5), n(.5), n(.5), r(s.B, m) * 2 * math.pi, n(.17), r(s.B, m) * 2 - 1], -1)], -1)

    def resample(s, th, lw):
        """systematic resampling to N"""
        w = torch.softmax(lw, 1).cumsum(1); w = w / w[:, -1:]; u = (torch.arange(s.N, device=s.dev) + torch.rand(s.B, 1, device=s.dev, generator=s.g)) / s.N; i = torch.searchsorted(w, u.contiguous()).clamp_max(th.shape[1] - 1); return i

    def update(s, E0, E1):
        """Move the cloud from evidence E0 to E1 in as many gentle stages as needed, jittering it (differential-evolution steps) at each stage."""
        th = s.th; first = th.shape[1] != s.N; B = s.B; beta = torch.zeros(B, 1, device=s.dev); l0 = s.like(th, E0) if E0 else torch.zeros(th.shape[:2], device=s.dev); l1 = s.like(th, E1); pr = s.prior(th)
        dead = (pr > -1e8).sum(1) < 10
        if dead.any(): s.R = None; pr = s.prior(th)
        base = torch.where(pr < -1e8, pr, torch.zeros_like(pr))
        for stage in range(30):
            lo, hi = beta.clone(), torch.ones_like(beta); d = l1 - l0; need = .25 * (s.N if first else th.shape[1])
            def ess(b): w = torch.softmax((b - beta) * d + base, 1); return 1 / (w ** 2).sum(1, keepdim=True)
            t = torch.where(ess(hi) >= need, hi, lo); fin = t >= 1
            for _ in range(12): mid = (lo + hi) / 2; g = ess(mid) >= need; lo = torch.where(g, mid, lo); hi = torch.where(g, hi, mid)
            t = torch.where(fin, hi.new_ones(hi.shape), lo.clamp_min(beta + 1e-4)).clamp_max(1.); i = s.resample(th, (t - beta) * d + base); pick = lambda a: a.gather(1, i if a.dim() == 2 else i[..., None].expand(-1, -1, a.shape[-1])); beta = t
            th, l0, l1, pr = pick(th), pick(l0), pick(l1), pick(pr); base = torch.zeros_like(pr); first = False; done = bool((beta >= 1).all())
            for k in range(s.c["moves"] * (2 if done else 1)):
                j, m = (torch.randint(s.N, (B, s.N), device=s.dev, generator=s.g) for _ in range(2)); e = th.gather(1, j[..., None].expand(-1, -1, 9)) - th.gather(1, m[..., None].expand(-1, -1, 9)); e[..., 6] = torch.remainder(e[..., 6] + math.pi, 2 * math.pi) - math.pi; e[..., 8] = 0
                g = (.3, .6, 1.)[k % 3] * torch.rand(B, s.N, 1, device=s.dev, generator=s.g) ** .5; new = th + g * e + torch.randn(th.shape, device=s.dev, generator=s.g) * torch.tensor([.02, .02, .02, .01, .01, .01, .02, .01, 0.], device=s.dev); new[..., 6] = torch.remainder(new[..., 6], 2 * math.pi)
                p1 = s.prior(new); n1 = s.like(new, E1); n0 = s.like(new, E0) if E0 else torch.zeros_like(n1); a = beta * (n1 - l1) + (1 - beta) * (n0 - l0) + p1 - pr; y = torch.log(torch.rand(a.shape, device=s.dev, generator=s.g)) < a
                th = torch.where(y[..., None], new, th); l0, l1, pr = torch.where(y, n0, l0), torch.where(y, n1, l1), torch.where(y, p1, pr)
            if done: break
        s.th = th

    def belief(s):
        """Per search: probability of each setting being the best, and how spread out the cloud is (steps)."""
        c = torch.round(s.th[..., :3] + s.c["slack"] * torch.randn(s.B, s.N, 3, device=s.dev, generator=s.g)).long().cpu().numpy(); out = []   # slack: the formula itself is only good to about a quarter step
        sd = s.th[..., :3].std(1).norm(dim=-1).cpu().numpy()
        for b in range(s.B): q, k = np.unique(c[b], axis=0, return_counts=True); o = np.argsort(-k, kind="stable"); out.append(([tuple(a) for a in q[o].tolist()], k[o] / s.N, float(sd[b])))
        return out

    def best_probe(s, bel, act):
        """For each search in `act`: the un-imaged setting near the action whose image is expected to settle most about WHERE the best setting is."""
        r = s.c["reach"]; g = torch.stack(torch.meshgrid(*[torch.arange(-r, r + 1.)] * 3, indexing="ij"), -1).reshape(-1, 3).to(s.dev); bl = s.blur(s.th[:, ::8], s.pos[:, :s.n])[..., 0]; bl = bl / bl.mean(2, keepdim=True); have = torch.arange(s.n, device=s.dev)[None] < torch.tensor([len(q) for q in s.seen], device=s.dev)[:, None]; i = torch.where(have, bl.mean(1), torch.full_like(bl[:, 0], 1e9)).argmin(1); ctr = s.pos[torch.arange(s.B, device=s.dev), i]; X = ctr[:, None] + g; M = X.shape[1]
        P = 768; th = s.th[:, torch.randperm(s.N, device=s.dev, generator=s.g)[:P]]; cell = torch.round(th[..., :3]); G = 10; lab = torch.full((s.B, P), G, device=s.dev)
        for b in act:
            for k, q in enumerate(bel[b][0][:G]): lab[b][(cell[b] == torch.tensor(q, dtype=torch.float32, device=s.dev)).all(-1)] = k
        c = s.blur(th, X).transpose(1, 2); c = c.clamp(-3e3, 3e3)                                                                     # B M P 3
        n = torch.tensor([len(q) for q in s.seen], device=s.dev).clamp_min(1); w = 1 / (1 / (s.S / n[:, None]).clamp_min(1e-9) + 1 / s.S); XX = torch.einsum("bf,fa,fc->bac", w, s.X, s.X); xg = torch.einsum("bf,fa->ba", w, s.X); XX = XX - xg[..., None] * xg[:, None] / (w.sum(1) + 1 / s.c["gain"] ** 2)[:, None, None]
        near = torch.linalg.inv(XX + 1e-9 * torch.eye(3, device=s.dev))[:, None]
        def ent(W): w = W[:, None, :, None]; t = w.sum(2, keepdim=True).clamp_min(1e-9); mu = (w * c).sum(2, keepdim=True) / t; e = (c - mu) * (w / t).sqrt(); C = e.transpose(-1, -2) @ e; loss = .3 * (mu[..., 0, 0].abs() + 1); return .5 * torch.linalg.slogdet(C + near + torch.diag_embed(torch.stack([loss ** 2] * 3, -1)) * .1)[1]
        score = ent(torch.ones(s.B, P, device=s.dev))
        for k in range(G + 1): m = (lab == k).float(); score = score - m.mean(1)[:, None] * ent(m)
        score = score.cpu().numpy(); X = X.long().cpu().numpy(); out = {}
        for b in act:
            for i in np.argsort(-score[b]):
                x = tuple(X[b, i].tolist())
                if x in s.seen[b] or x in s.bad[b]: continue
                if s.bad[b] and min(max(abs(p - q) for p, q in zip(x, y)) for y in s.seen[b]) > s.c["after"]: continue   # after any refusal, stay within one step of something already imaged
                out[b] = x; break
        return out

    def run(s):
        c = s.c; s.R = None
        for b in range(s.B): s.look(b, (0, 0, 0))
        for p in c["probes"].split(","):
            for b in range(s.B): s.look(b, PROBES[p])
        s.th = s.draw(c["first"]); E0 = None; res = [None] * s.B
        while True:
            s.n = max(len(q) for q in s.seen); m = max(len(q) for q in s.bad); s.R = torch.full((s.B, m, 3), 999., device=s.dev) if m else None
            for b in range(s.B):
                for j, q in enumerate(s.bad[b]): s.R[b, j] = torch.tensor(q, dtype=torch.float32)
            E1 = s.evidence()
            if E0 is not None and E0[0].shape != E1[0].shape: k, o = E1[0].shape[-1], E0[0].shape[-1]; H = torch.zeros_like(E1[0]); H[:, :o, :o] = E0[0]; h = torch.zeros_like(E1[1]); h[:, :o] = E0[1]; E0 = (H, h)
            s.update(E0, E1); E0 = E1; bel = s.belief(); ask, want = {}, []
            for b in range(s.B):
                if s.over[b]: continue
                cells, p, sd = bel[b]; left = c["limit"] - s.cost[b]; im = [(q, a) for q, a in zip(cells, p) if q in s.seen[b]]; top = cells[0]; s.trail[b][-1].append([*top, round(float(p[0]), 3), round(sd, 2)])
                sure = top in s.seen[b] and p[0] >= c["stop"]
                if sure or left <= (1 if im and im[0][0] != s.last[b] else 0) or left <= 0:
                    ans = im[0][0] if im else s.last[b]; s.over[b] = True; res[b] = dict(answer=ans, images=s.cost[b] + (ans != s.last[b]), p=round(float(im[0][1]) if im else 0., 3), right=tuple((s.st[b] + ans).tolist()) == (0, 0, 0)); continue
                if top not in s.seen[b] and (sd <= c["spread"] or p[0] >= c["jump"] > 0): ask[b] = top
                else: want.append(b)
            if want: ask.update(s.best_probe(bel, want))
            for b in want:
                if b in ask: continue
                top = bel[b][0][0]                                                                                              # nothing useful left to probe here: go to the favourite, or settle for the best one imaged
                if top not in s.seen[b]: ask[b] = top
                else: s.over[b] = True; res[b] = dict(answer=top, images=s.cost[b] + (top != s.last[b]), p=round(float(bel[b][1][0]), 3), right=tuple((s.st[b] + top).tolist()) == (0, 0, 0))
            if not ask: break
            for b, x in ask.items(): s.look(b, x)
        return res


def main():
    a = sys.argv[1:]; cfg = dict(CFG); opt = {"signal": "corrected", "per": 0, "vols": ""}; i = 2
    while i < len(a):
        if a[i] == "--set": k, v = a[i + 1].split("=", 1); cfg[k] = type(CFG[k])(v)
        else: opt[a[i][2:]] = a[i + 1]
        i += 2
    dev = "cuda" if torch.cuda.is_available() else "cpu"; data = load("outputs/probe_jump/spectra.npz"); vols = {int(q) for q in str(opt["vols"]).split(",") if q}; per = int(opt["per"]); rows, cnt = [], {}
    for r in csv.DictReader(open(a[0], encoding="utf-8")):
        v = int(r["volume_id"][-2:]); h = max(o[0] for o in data[v][0])
        if vols and v not in vols: continue
        if per and cnt.get(v, 0) >= per: continue
        cnt[v] = cnt.get(v, 0) + 1; rows.append((v, tuple(int(r[k]) - h for k in ("iz", "ix", "iy"))))
    done = {}
    try: done = {(q["vol"], *q["start"]): q for q in map(json.loads, open(a[1]))}
    except FileNotFoundError: pass
    todo = [r for r in rows if (r[0], *r[1]) not in done]; t = time.time(); f = open(a[1], "a")
    for i in range(0, len(todo), cfg["batch"]):
        part = todo[i:i + cfg["batch"]]; cfg["seed"] = CFG["seed"] + i; s = Search(data, part, opt["signal"], cfg, dev); res = s.run()
        for (v, o), q, tr in zip(part, res, s.trail): q.update(vol=v, start=o, trail=tr); done[(v, *o)] = q; f.write(json.dumps(q) + "\n")
        f.flush(); print(f"{len(done)}/{len(rows)} searches, {100*np.mean([q['right'] for q in done.values()]):.1f}% right so far, {(time.time()-t)/(i+len(part)):.2f}s each", flush=True)
    v = np.array([q["vol"] for q in done.values()]); R = np.array([q["right"] for q in done.values()], float); N = np.array([q["images"] for q in done.values()], float); u = np.unique(v); m = np.array([[100 * R[v == k].mean(), N[v == k].mean()] for k in u]); sd = m.std(0, ddof=1) if len(u) > 1 else [0, 0]
    near = np.mean([max(abs(x + y) for x, y in zip(q["start"], q["answer"])) <= 1 for q in done.values()])
    print(f"RESULT {a[1]} {opt['signal']}: {m[:,0].mean():.1f} ± {sd[0]:.1f}% right in {m[:,1].mean():.1f} ± {sd[1]:.1f} images; within one step {100*near:.0f}%; {len(R)} searches, {len(u)} samples | " + " ".join(f"{k}:{a:.0f}" for k, a in zip(u, m[:, 0])))


if __name__ == "__main__": main()
