"""``landscape_bo`` run for many searches at once on a GPU, with more sharpness measures,
acquisition functions and pre-stop checks. Used to tune and compare; same rules and charges.

Acquisition functions (``pick``):
  mix       the favourite once it is likely enough (``switch``), otherwise ``spread``
  map       always the most likely setting not imaged yet
  spread    where the guesses about the best setting disagree most about the score
  info      largest expected information about which setting is best
  ei, ucb   expected improvement / upper confidence bound on the score itself
  thompson  a setting drawn from the odds;  toptwo  the favourite or its drawn challenger

``real=True`` uses recorded images only; its two halves can be switched on alone:
  real_maps  training maps stop at the recorded range; past it they fall by ``fall`` per position (0 is
             flat) with ``gap`` more uncertainty per position
  refuse     asking for a setting outside the recorded range costs one image and returns no image, only
             which knob is past its limit. Settings past that limit are not asked for again and cannot be
             the answer. Nothing else is concluded: the recorded grids are centred on the best setting,
             so treating their edges as a clue would give the answer away. ``limits=False`` is stricter
             still: only the setting asked for is ruled out.
``level`` and ``lift`` set what the search expects the best setting to score; see ``level``.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import product

import numpy as np
import torch

from baselines import bench
from baselines import guided_search as G
from baselines.landscape_bo import DEFAULTS, FAR, REACH, _outside

BANK = G.REPO / "outputs/baselines/bank"
N = 2 * REACH + 1
W = 2 * FAR + 1
DEV = "cuda" if torch.cuda.is_available() else "cpu"
WHERE = np.stack(np.unravel_index(np.arange(N ** 3), (N,) * 3), 1) - REACH
KEEP = {5: 500_000, 9: 200_000, 14: 80_000}


# Samples recorded on the same day (first, last); ``skip_day`` keeps them out of each other's training maps.
DAYS = ((1, 7), (8, 13), (14, 15), (16, 17), (18, 24), (25, 31), (32, 40))


def same_day(v):
    n = int(v[4:])
    a, b = next(d for d in DAYS if d[0] <= n <= d[1])
    return tuple(f"vol_{i:02d}" for i in range(a, b + 1))


def _train(fold, skip=()):
    return [u for u in next(f for f in bench.active().plan()["folds"] if f["fold"] == fold)["train"] if u not in skip]


@lru_cache(maxsize=None)
def logs(v, measure):
    """Log of a measure on the sample's grid with its 2-step margin. ``a+b`` averages two logs."""
    if "+" in measure:
        a, b = measure.split("+")
        return (logs(v, a) + gain(a, v) * 0 + logs(v, b) * gain(b, v) / gain(a, v)) / 2
    t = G.table(v)
    if "measure__" + measure in t:
        f = t["measure__" + measure]
    else:
        with np.load(BANK / f"{v}.npz") as z:
            f = z[measure]
    return np.log(np.maximum(np.asarray(f, float), 0) + 1e-12)


@lru_cache(maxsize=None)
def _drop(v, measure):
    """Typical fall of the measure one step from the best setting."""
    f, c = logs(v, measure), tuple(int(k) + 2 for k in G.center(v))
    return float(np.median([f[c] - f[tuple(np.add(c, d))] for d in np.vstack([np.eye(3, dtype=int), -np.eye(3, dtype=int)])]))


@lru_cache(maxsize=None)
def gain(measure, v, skip=()):
    """Puts measures on the scale of ``lmin``, using only the training samples of v's fold."""
    train = _train(G.fold_of(v), skip)
    return float(np.median([_drop(u, "lmin") for u in train]) / max(np.median([_drop(u, measure) for u in train]), 1e-3))


@lru_cache(maxsize=None)
def level(measure, v, how, skip=()):
    """What to subtract from a scaled log measure, from the training samples' values at their best settings.

    The belief expects the best setting to score about 0 (give or take ``bias``). ``train`` makes that
    true for any measure. ``lmin`` gives every measure the offset raw ``lmin`` has (about +6), which pulls
    the guesses towards settings already imaged; ``lift`` sets that pull directly on top of ``train``.
    ``None`` leaves the values alone, which only suits ``lmin``.
    """
    if not how:
        return 0.0
    train = _train(G.fold_of(v), skip)
    top = lambda m: float(np.median([logs(u, m)[tuple(int(k) + 2 for k in G.center(u))] for u in train]))
    return top(measure) * gain(measure, v, skip) - (top("lmin") if how == "lmin" else 0.0)


def _padded(v, measure, scale, real=False, fall=0.0):
    f, c = logs(v, measure) * scale, G.center(v) + 2
    if real:
        f, c = f[2:-2, 2:-2, 2:-2], c - 2
    f = np.pad(f, [(FAR - int(a), FAR - int(n - 1 - a)) for a, n in zip(c, f.shape)], mode="edge")
    if real and fall:
        f = f - fall * _beyond(v)
    return (f - f[FAR, FAR, FAR]).astype(np.float32)


def _beyond(v):
    """Positions past the recorded range of sample v, for each offset from its best setting."""
    d = np.abs(np.arange(W) - FAR)
    g = [np.maximum(d - int(c), 0) for c in G.center(v)]
    return np.maximum(np.maximum(g[0][:, None, None], g[1][None, :, None]), g[2][None, None, :]).astype(np.float32)


@lru_cache(maxsize=2)
def unknown(fold, n_scales, skip=()):
    """``_beyond`` for each training sample, with the index of the sample behind every library entry."""
    train = _train(fold, skip)
    owner = np.repeat(np.arange(len(train)), 8 * n_scales)  # symmetric, so flips share one map
    return torch.tensor(np.stack([_beyond(u) for u in train])).reshape(len(train), -1).to(DEV), torch.tensor(owner, device=DEV)


@lru_cache(maxsize=3)
def library(fold, measure, scales, skip=(), real=False, fall=0.0):
    train = _train(fold, skip)
    val = next(f for f in bench.active().plan()["folds"] if f["fold"] == fold)["val"][0]
    out = []
    for u in train:
        g = _padded(u, measure, gain(measure, val, skip), real, fall)
        out += [g[::s[0], ::s[1], ::s[2]] * k for s in product((1, -1), repeat=3) for k in scales]
    return torch.tensor(np.stack(out)).reshape(len(out), -1).to(DEV)


@lru_cache(maxsize=None)
def _reach_risk(fold, real=False):
    """R[c, x] = P(x lies outside the area if the best setting is c)."""
    d = np.abs(WHERE[:, None] - WHERE[None]).max(-1)
    out = _outside(fold)
    if real:
        out = np.append(out[2:], [1.0, 1.0])  # the recorded range ends two positions earlier
    return torch.tensor(out[d], dtype=torch.float32, device=DEV)


@lru_cache(maxsize=None)
def _dilate():
    d = np.abs(WHERE[:, None] - WHERE[None]).max(-1)
    return torch.tensor(d <= 1, device=DEV)


FLAT = torch.tensor(WHERE, device=DEV)


def _ranked(a, jitter):
    """Rounded, with ties broken by a fixed random order: GPU sums differ in the last digit from run to run."""
    return torch.round(a * 1e5) / 1e5 + jitter


def _cell(x):
    """Index of an offset in the N^3 box."""
    y = x + REACH
    return (y[..., 0] * N + y[..., 1]) * N + y[..., 2]


def _batch(fold, runs, p, seed, skip=()):
    ms, B = p["measures"], len(runs)
    real, maps, gap = p.get("refuse", p.get("real", False)), p.get("real_maps", p.get("real", False)), float(p.get("gap", 0.0))
    libs = [library(fold, m, tuple(p["scales"]), skip, maps, float(p.get("fall", 0.0))) for m in ms]
    T, H, R, where = len(libs[0]), N ** 3, _reach_risk(fold, real), FLAT
    past, owner = unknown(fold, len(p["scales"]), skip) if maps and gap else (None, None)
    tabs = [[np.asarray(logs(v, m) * gain(m, v, skip) - level(m, v, p.get("level"), skip) + p.get("lift", 0.0), np.float32) for m in ms] for v, _ in runs]
    ctr, start = np.array([G.center(v) for v, _ in runs]), np.array([a for _, a in runs])
    ax = np.abs(WHERE)
    prior1 = torch.tensor((-p["tail"] * np.maximum(ax - p["soft"], 0)).sum(1), dtype=torch.float32, device=DEV)
    s = torch.zeros(len(ms), 4, B, T * H, device=DEV)
    t_i = c_i = None
    prior = prior1.repeat(T)[None].expand(B, -1)
    alive, x = np.arange(B), np.zeros((B, 3), int)
    seen = torch.zeros(B, H, dtype=torch.bool, device=DEV)
    closed, refused = torch.zeros(B, H, dtype=torch.bool, device=DEV), [0] * B
    top, topc = torch.full((B,), -1e9, device=DEV), torch.zeros(B, dtype=torch.long, device=DEV)
    path, result = [[] for _ in range(B)], [None] * B
    gen = torch.Generator(device=DEV).manual_seed(seed)
    jitter = torch.tensor(np.random.default_rng(seed).random(H) * 4e-6, dtype=torch.float32, device=DEV)
    for n in range(1, p["images"] + 1):
        # Take the images; leaving the area ends a search.
        pos = start[alive] + x
        bad = ((pos < -2) | (pos >= 2 * ctr[alive] + 3)).any(1)
        shut = ((pos < 0) | (pos > 2 * ctr[alive])).any(1) if real else np.zeros(len(pos), bool)
        if real:
            bad[:] = False
        for j in np.flatnonzero(bad):
            result[alive[j]] = (False, n - 1, "left_area", tuple(int(a) for a in pos[j]), path[alive[j]])
        if bad.any():
            k = torch.tensor(np.flatnonzero(~bad), device=DEV)
            alive, x, pos, shut = alive[~bad], x[~bad], pos[~bad], shut[~bad]
            s, prior, seen, closed, top, topc = s[:, :, k], prior[k], seen[k], closed[k], top[k], topc[k]
            if t_i is not None:
                t_i, c_i = t_i[k], c_i[k]
            if not len(alive):
                break
        b = len(alive)
        y = torch.tensor(np.array([[0.0 if o else tabs[a][k][tuple(q + 2)] for a, q, o in zip(alive, pos, shut)] for k in range(len(ms))], np.float32), device=DEV)
        for a, q in zip(alive, pos):
            path[a].append(tuple(int(i) for i in q))
        xt = torch.tensor(x, device=DEV)
        here = _cell(xt)
        ok_img = torch.tensor(~shut, device=DEV)
        seen[torch.arange(b, device=DEV), here] = ok_img
        for j in np.flatnonzero(shut):
            refused[alive[j]] += 1
            if not p.get("limits", True):  # strict: only this one setting is ruled out
                closed[j, here[j]] = True
                continue
            for axis in range(3):  # the knob past its limit, and everything further that way
                if pos[j][axis] < 0:
                    closed[j] |= where[:, axis] <= int(x[j][axis])
                elif pos[j][axis] > 2 * ctr[alive[j]][axis]:
                    closed[j] |= where[:, axis] >= int(x[j][axis])
        better = (y[0] > top) & ok_img
        top, topc = torch.where(better, y[0], top), torch.where(better, here, topc)
        d = FAR + xt[:, None] - where[None]
        at = (d[..., 0] * W + d[..., 1]) * W + d[..., 2]
        logp = prior.clone()
        for k, lib in enumerate(libs):
            m = lib[:, at.reshape(-1)].reshape(T, b, H).permute(1, 0, 2).reshape(b, -1) if t_i is None else lib[t_i, at.gather(1, c_i)]
            r = y[k][:, None] - m
            var = p["noise"][k % len(p["noise"])] ** 2 + (p["grow"] * m) ** 2
            if past is not None:
                e = past[:, at.reshape(-1)][owner].reshape(T, b, H).permute(1, 0, 2).reshape(b, -1) if t_i is None else past[owner[t_i], at.gather(1, c_i)]
                var = var + (gap * e) ** 2
            q = 1 / var
            if real:  # a refused request says nothing
                f = ok_img[:, None].float()
                s[k, 0] += f * q; s[k, 1] += f * r * q; s[k, 2] += f * r * r * q; s[k, 3] += f * 0.5 * torch.log(q)
            else:
                s[k, 0] += q; s[k, 1] += r * q; s[k, 2] += r * r * q; s[k, 3] += 0.5 * torch.log(q)
            free = s[k, 0] + p["bias"] ** -2
            logp += p["temper"] * (s[k, 3] - 0.5 * torch.log(free) - 0.5 * (s[k, 2] - s[k, 1] ** 2 / free))
        if real:
            logp = logp.masked_fill(closed.repeat(1, T) if t_i is None else closed.gather(1, c_i), -torch.inf)
        w = torch.exp(logp - logp.max(1, keepdim=True).values)
        keep = KEEP.get(n)
        if keep and keep < w.shape[1]:
            w, i = torch.topk(w, keep, dim=1, sorted=False)
            if t_i is None:
                t_i, c_i = i // H, i % H
            else:
                t_i, c_i = t_i.gather(1, i), c_i.gather(1, i)
            s = torch.stack([torch.stack([s[k, j].gather(1, i) for j in range(4)]) for k in range(len(ms))])
            prior = prior.gather(1, i)
        w = w / w.sum(1, keepdim=True)
        pc = w.reshape(b, T, H).sum(1) if t_i is None else torch.zeros(b, H, device=DEV).scatter_add_(1, c_i, w)
        ans = _ranked(pc, jitter).argmax(1)
        P = pc.gather(1, ans[:, None])[:, 0]
        rows = torch.arange(b, device=DEV)
        imaged = seen[rows, ans]
        for a, o, pp, im in zip(alive, ans.tolist(), P.tolist(), imaged.tolist()):
            path[a][-1] = (path[a][-1], tuple(int(i) for i in start[a] + WHERE[o]), pp, im)
        # Stop?
        sure = (P >= p["stop"]) & imaged
        if p.get("top"):
            sure &= topc == ans
        risk = pc @ R
        allowed = ~seen & ~closed & (risk <= p["risk"])
        force = torch.full((b,), -1, device=DEV)
        if p.get("sides") or p.get("rivals"):
            A = where[ans]
            if p.get("rivals"):
                o = torch.topk(pc.scatter(1, ans[:, None], -1.0), p["rivals"], dim=1).indices
                free = allowed.gather(1, o)
                first = free.float().argmax(1)
                force = torch.where(free.any(1), o[rows, first], force)
            else:
                best = torch.full((b,), -1.0, device=DEV)
                for axis in range(3):
                    e = torch.zeros(3, dtype=torch.long, device=DEV); e[axis] = 1
                    side = []
                    for sg in (1, -1):
                        z = A + sg * e
                        ok = (z.abs() <= REACH).all(1)
                        i = _cell(z.clamp(-REACH, REACH))
                        side.append((i, ok & allowed[rows, i], ok & seen[rows, i], pc[rows, i]))
                    done1 = side[0][2] | side[1][2]
                    for j, (i, free, sn, pr) in enumerate(side):
                        want = free & ~done1 & (pr >= side[1 - j][3]) if p["sides"] == "axis" else free
                        up = want & (pr > best)
                        force, best = torch.where(up, i, force), torch.where(up, pr, best)
        stop = sure & (force < 0)
        if n == p["images"]:
            stop[:] = True
            if p.get("top_last"):
                ans = topc
        for j in torch.nonzero(stop).flatten().tolist():
            final = tuple(int(i) for i in start[alive[j]] + WHERE[int(ans[j])])
            result[alive[j]] = (final == tuple(int(i) for i in ctr[alive[j]]), n, "answer", final, path[alive[j]])
        if bool(stop.all()):
            break
        # Next image.
        nxt = torch.where(sure, force, torch.full_like(force, -1))
        unseen = torch.where(seen | closed, -1.0, pc)
        fav = _ranked(unseen, jitter).argmax(1)
        pick = p["pick"]
        if pick == "thompson":
            choice = torch.multinomial(torch.where(allowed, pc, 0.0) + 1e-12 * (~seen & ~closed), 1, generator=gen)[:, 0]
        elif pick == "toptwo":
            rival = torch.multinomial(torch.where(allowed, pc, 0.0).scatter(1, ans[:, None], 0.0) + 1e-12 * (~seen & ~closed), 1, generator=gen)[:, 0]
            choice = torch.where(imaged, rival, ans)
        elif pick == "map":
            choice = fav
        else:
            tops = torch.topk(_ranked(pc, jitter), p.get("around", 12), dim=1).indices
            near = _dilate()[tops].any(1) & ~seen & ~closed
            low = torch.where(near, risk, 9.0).min(1, keepdim=True).values
            near &= risk <= torch.clamp(low, min=p["risk"])
            K = int(near.sum(1).max())
            sc, cx = torch.topk(near.float() - 1e-6 * torch.arange(H, device=DEV), K, dim=1)
            valid = sc > 0.5
            h = min(p.get("guesses", 4000), w.shape[1])
            wh, i = torch.topk(w, h, dim=1)
            wh = torch.where(wh > wh[:, :1] * 1e-6, wh, 0.0)
            wh = wh / wh.sum(1, keepdim=True)
            th, ch = (i // H, i % H) if t_i is None else (t_i.gather(1, i), c_i.gather(1, i))
            value = torch.zeros(b, K, device=DEV)
            for k, lib in enumerate(libs):
                sh = s[k, 1].gather(1, i) / (s[k, 0].gather(1, i) + p["bias"] ** -2)
                dx = FAR + where[cx][:, :, None] - where[ch][:, None]
                raw = lib[th[:, None].expand(-1, K, -1), (dx[..., 0] * W + dx[..., 1]) * W + dx[..., 2]]
                mu, va = raw + sh[:, None], p["noise"][k % len(p["noise"])] ** 2 + (p["grow"] * raw) ** 2
                if past is not None:
                    va = va + (gap * past[owner[th][:, None].expand(-1, K, -1), (dx[..., 0] * W + dx[..., 1]) * W + dx[..., 2]]) ** 2
                ww = wh[:, None]
                mean, m2 = (ww * mu).sum(2), (ww * (va + mu * mu)).sum(2)
                total = (m2 - mean ** 2).clamp_min(1e-9)
                if pick in ("ei", "ucb"):
                    if k == 0:
                        sd = total.sqrt()
                        if pick == "ucb":
                            value = mean + p.get("beta", 1.0) * sd
                        else:
                            z = (mean - top[:, None]) / sd
                            nd = torch.distributions.Normal(0.0, 1.0)
                            value = sd * (z * nd.cdf(z) + torch.exp(nd.log_prob(z)))
                    continue
                cc = ch[:, None].expand(-1, K, -1)
                g = torch.zeros(b, K, H, device=DEV)
                wm = g.scatter_add(2, cc, ww * mu)
                wc = torch.zeros(b, H, device=DEV).scatter_add_(1, ch, wh)[:, None]
                between = (wm ** 2 / wc.clamp_min(1e-12)).sum(2)
                if pick == "info":
                    w2 = g.scatter_add(2, cc, ww * (va + mu * mu))
                    vc = (w2 / wc.clamp_min(1e-12) - (wm / wc.clamp_min(1e-12)) ** 2).clamp_min(1e-6)
                    value = value + 0.5 * torch.log(total) - 0.5 * (wc * torch.log(vc)).sum(2)
                else:
                    value = value + (between - mean ** 2) / (m2 - between).clamp_min(1e-9)
            choice = cx[rows, torch.where(valid, _ranked(value, jitter[cx]), -1e9).argmax(1)]
            if pick == "mix":
                choice = torch.where((P >= p["switch"]) & ~imaged, fav, choice)
        nxt = torch.where(nxt >= 0, nxt, choice)
        go = torch.nonzero(~stop).flatten()
        alive = alive[(~stop).cpu().numpy()]
        x = WHERE[nxt[go].cpu().numpy()]
        s, prior, seen, closed, top, topc = s[:, :, go], prior[go], seen[go], closed[go], top[go], topc[go]
        if t_i is not None:
            t_i, c_i = t_i[go], c_i[go]
    return [(*r, k) for r, k in zip(result, refused)]


@torch.no_grad()
def play(starts, params, batch=12, seed=0):
    """[(right, images, outcome, final, path, refused requests)] for each (sample, start), in order."""
    p = {**DEFAULTS, **params}
    out, by = [None] * len(starts), {}
    for i, (v, at) in enumerate(starts):
        by.setdefault((G.fold_of(v), same_day(v) if p.get("skip_day") else ()), []).append(i)
    for (fold, skip), idx in sorted(by.items()):
        for k in range(0, len(idx), batch):
            part = idx[k:k + batch]
            for i, r in zip(part, _batch(fold, [(starts[i][0], tuple(starts[i][1])) for i in part], p, seed + k, skip)):
                out[i] = r
    return out
