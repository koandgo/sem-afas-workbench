import sys, json, time, os
from functools import lru_cache
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np, torch
D = json.loads('{"sh":[[7,7,7],[7,7,7],[7,7,7],[7,7,7],[7,7,7],[7,7,7],[7,7,7],[7,7,7],[7,7,7],[7,7,7],[7,7,7],[7,7,7],[7,7,7],[11,11,11],[11,11,11],[9,9,9],[9,9,9],[9,9,9],[9,9,9],[9,9,9],[9,9,9],[9,9,9],[9,9,9],[9,9,9],[9,9,9],[9,9,9],[9,9,9],[9,9,9],[9,9,9],[9,9,9],[9,9,9],[9,9,9],[9,9,9],[9,9,9],[9,9,9],[9,9,9],[9,9,9],[9,9,9],[9,9,9],[9,9,9]],"folds":[{"fold":0,"val":["vol_01","vol_02","vol_05","vol_09","vol_16","vol_20","vol_28","vol_39"]},{"fold":1,"val":["vol_11","vol_12","vol_21","vol_25","vol_26","vol_29","vol_33","vol_37"]},{"fold":2,"val":["vol_04","vol_06","vol_18","vol_19","vol_22","vol_24","vol_27","vol_35"]},{"fold":3,"val":["vol_07","vol_10","vol_15","vol_17","vol_31","vol_32","vol_34","vol_40"]},{"fold":4,"val":["vol_03","vol_08","vol_13","vol_14","vol_23","vol_30","vol_36","vol_38"]}],"rls":[0.9792,0.8333,0.9583,0.9792,0.9792,0.9167,0.4167,0.8958,0.6875,0.0417,0.9375,0.625,0.2292,0.1875,0.5833,0.3958,0.4583,0.6667,0.8958,0.8542,0.2083,0.5,0.6458,0.3958,0.7292,0.875,0.6875,0.25,0.7917,0.7708,0.8125,0.5833,0.9375,0.875,0.2292,0.8958,0.1667,0.9583,0.6667,0.7292],"rln":[16.33,19.81,16.92,15.29,16.38,16.67,19.5,18.12,20.94,21.94,16.08,20.9,23.04,21.6,18.71,21.9,20.85,19.92,16.83,18.85,22.12,21.42,19.5,22.54,20.5,18.75,21.38,22.48,19.21,18.42,19.27,17.42,17.4,19.12,22.65,18.08,21.98,17.17,21.08,20.27],"st":"NwEkADUBQwC9AAMBzAAKAPEAqQB7AJYACQAgAGsAiwA5AQQAKABFAeUAUwGjACYBSwEIANAAFwADAVQAxADbACsBJgCJAAEATwHeABEB+ADkAAAALwGyANIA9QBBADoAiADwAMAARgDoALgArwARACYAsgAVARgAUwA2ABwA+gBKAFEBEgC2AOsAnQBUABsByQAgABcBMwCvAF8ALgCKAGIAJQEWAPAABQA2ACcBdACkAB8AUgBJAL0AMwANAREAyABWAA4BugAfAJUA+AAsATUAowABAU0BLgAEAXgAAgEmAfcANgAmAFUAGgA+AZ8AUgHTAFMAOAAyAXcANAA/AQEBFACgABMBFgEXAAoANQGzAEEA6gAyAHUAYgA7AVQAJQEeABkAOAEEAV8ASQF/ABUBCgEyAHkAxwAaAZoAFAApACUAVQHiANoAUgFSAE4AbQAyABIAzQCoAJsAAQFPAD0A6wApAIsAfAAEAAIAOwFWAawA0QBDAbcAKwEoAVcAXQAYAPQAQAFFAVYAvwCWAC8ATAGVAIoAGAFRAbQAIwDJBJQEfAISBdABXwD3AeoBEgQSA8wARAKiA30C0wQIAtAElAPVAXwELwLcAQoByAQjA0AEtAPOABAFygGbA0oB4ACzAsIBMgHhAL4BpwBoAU0AFADAAiQBHQKLAqECBwJcASIBqgJKANoAWALxAQACcwGQAicCrQL1ALkAqQBTAIEB5AF/AlgCsQJvADkCFgC3AlIABwEEAokAuQBqAbsAJQBUAr4CGgF/AbwApQBXAsMC9gCsAIQC/wAdALYCjQGdAMQANALdAbEA6gHCAXoCsgEsAo4BMAEyAc4CyQBcAj4AawFTAKMBDAC6AK8BDALoAHYAMQGzAWQA7QAFAR0C+wBpAmYAUgF2AH8ClgBZAngCUgCyAiECyQGhARYC3AF1AoIAfQEUALsAkAF5AcIBsQF9AKgBLwKuAIoAkACbAtgAiAA7AtAASAG8AFMBzgHVAIkCoAESAGsBWAJHAsoCegCvAqwANAHvABQAvwDjAaoAeAFuAgABFwG0AnECEgAXAeoBhAFJAEQCXQBiArwCrQIdAlsAWQH7AbMBQgBFACMC3QErAsYCvAJgAdgBOwHoAC8CPAKHAGEAFgJ8AYQC5wFvAYUCPwCJAqAAtALRABIBewCjALsCqQCZAcMAUQGJAagCAAFUAL4A9QGaAs8BLQKwAq0BwQKrAq4BKwA0AiUCLQCLAVUCGQLLAiMBIAAuAXUBggB4AEMC1AI4ACwBuAGFAVYA/QGUAX4AZwGMAEIBSgFwAFkBAACSAV0B9QErAYoB1gBbAsYAZALNAY0CUAJcAJABKwCjAqsAiAGhAoIA6QFUAaEAnQCnADcCtADWASoAhwErAkkBDwHTAMACigETAMcBDgB5AMABmwCTABUB5ACvAUYAPAK9AP0BLQAIAI4CKgBqAVUAcwKzApMBTAChAaUAHgEhAhEBPALqALgBMgJAAQwCzAC9AcACHwBsAboAfgHSASkBsQCGAjACIgHVAucAfQCYARYBfQHjAA4ArwH1AUYAAwHNASEClwJEALcCoAE4AEEBFAD/AJgBfQAoAD0B0gJ4AlwCrwLzACMBDAASAngAVgHKARsC/QGYAEIAegAgATAA7gC1AUMCQwF/ApMCJAJGAuYAOQL8AakBJQLpAZ4BagBMAhcBUwE=","out":{"0":[0.0,0.0,0.0,0.0,0.0,0.0,0.28125,0.9375,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0],"1":[0.0,0.0,0.0,0.0,0.0,0.0,0.34375,0.9375,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0],"2":[0.0,0.0,0.0,0.0,0.0,0.0,0.34375,0.9375,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0],"3":[0.0,0.0,0.0,0.0,0.0,0.0,0.34375,0.96875,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0],"4":[0.0,0.0,0.0,0.0,0.0,0.0,0.3125,0.96875,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0]}}')
VS = [f'vol_{i:02d}' for i in range(1, 41)]
SH = dict(zip(VS, D['sh']))
FAR, REACH = (13, 6)
for q in D['folds']:
    q['train'] = [v for v in VS if v not in q['val']]
FOLD = np.array([next((q['fold'] for q in D['folds'] if v in q['val'])) for v in VS])
DEFAULTS = json.loads('{"measures": ["lmin"], "noise": [0.1], "grow": 0.15, "bias": 1.0, "scales": [0.75, 1.0, 1.33], "flips": true, "swap": false, "soft": 4.0, "tail": 3.0, "pick": "mix", "switch": 0.5, "risk": 0.05, "temper": 0.5, "stop": 0.8, "images": 24}')
ROOT = Path(os.environ.get('BANKS', '/tmp/fastgym'))
BANK = ROOT / 'bank'
NBANK = ROOT / 'nbank'
bench = NS(active=lambda: NS(plan=lambda: dict(folds=D['folds'])))
G = NS(center=lambda v: np.array(SH[v]) // 2, fold_of=lambda v: int(FOLD[VS.index(v)]))
_outside = lambda k: np.array(D['out'][str(k)])
N = 2 * REACH + 1
W = 2 * FAR + 1
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
WHERE = np.stack(np.unravel_index(np.arange(N ** 3), (N,) * 3), 1) - REACH
KEEP = {5: 500000, 9: 200000, 14: 80000}
DAYS = ((1, 7), (8, 13), (14, 15), (16, 17), (18, 24), (25, 31), (32, 40))

def same_day(v):
    n = int(v[4:])
    a, b = next((d for d in DAYS if d[0] <= n <= d[1]))
    return tuple((f'vol_{i:02d}' for i in range(a, b + 1)))

def _train(fold, skip=()):
    return [u for u in next((f for f in bench.active().plan()['folds'] if f['fold'] == fold))['train'] if u not in skip]

@lru_cache(maxsize=None)
def logs(v, measure):
    if '+' in measure:
        a, b = measure.split('+')
        return (logs(v, a) + gain(a, v) * 0 + logs(v, b) * gain(b, v) / gain(a, v)) / 2
    raw = measure.startswith('raw_')
    with np.load((BANK if raw else NBANK) / f'{v}.npz') as z:
        f = z[measure[4:] if raw else {'lmin': 'lmin2'}.get(measure, measure)]
    return np.log(np.maximum(np.asarray(f, float), 0) + 1e-12)

@lru_cache(maxsize=None)
def _drop(v, measure):
    f, c = (logs(v, measure), tuple((int(k) + 2 for k in G.center(v))))
    return float(np.median([f[c] - f[tuple(np.add(c, d))] for d in np.vstack([np.eye(3, dtype=int), -np.eye(3, dtype=int)])]))

@lru_cache(maxsize=None)
def gain(measure, v, skip=()):
    train = _train(G.fold_of(v), skip)
    return float(np.median([_drop(u, 'lmin') for u in train]) / max(np.median([_drop(u, measure) for u in train]), 0.001))

@lru_cache(maxsize=None)
def level(measure, v, how, skip=()):
    if not how:
        return 0.0
    train = _train(G.fold_of(v), skip)
    top = lambda m: float(np.median([logs(u, m)[tuple((int(k) + 2 for k in G.center(u)))] for u in train]))
    return top(measure) * gain(measure, v, skip) - (top('lmin') if how == 'lmin' else 0.0)

def _padded(v, measure, scale, real=False, fall=0.0):
    f, c = (logs(v, measure) * scale, G.center(v) + 2)
    if real:
        f, c = (f[2:-2, 2:-2, 2:-2], c - 2)
    f = np.pad(f, [(FAR - int(a), FAR - int(n - 1 - a)) for a, n in zip(c, f.shape)], mode='edge')
    if real and fall:
        f = f - fall * _beyond(v)
    return (f - f[FAR, FAR, FAR]).astype(np.float32)

def _beyond(v):
    d = np.abs(np.arange(W) - FAR)
    g = [np.maximum(d - int(c), 0) for c in G.center(v)]
    return np.maximum(np.maximum(g[0][:, None, None], g[1][None, :, None]), g[2][None, None, :]).astype(np.float32)

@lru_cache(maxsize=2)
def unknown(fold, n_scales, skip=()):
    train = _train(fold, skip)
    owner = np.repeat(np.arange(len(train)), 8 * n_scales)
    return (torch.tensor(np.stack([_beyond(u) for u in train])).reshape(len(train), -1).to(DEV), torch.tensor(owner, device=DEV))

@lru_cache(maxsize=3)
def library(fold, measure, scales, skip=(), real=False, fall=0.0):
    train = _train(fold, skip)
    val = next((f for f in bench.active().plan()['folds'] if f['fold'] == fold))['val'][0]
    out = []
    for u in train:
        g = _padded(u, measure, gain(measure, val, skip), real, fall)
        out += [g[::s[0], ::s[1], ::s[2]] * k for s in product((1, -1), repeat=3) for k in scales]
    return torch.tensor(np.stack(out)).reshape(len(out), -1).to(DEV)

@lru_cache(maxsize=None)
def _reach_risk(fold, real=False):
    d = np.abs(WHERE[:, None] - WHERE[None]).max(-1)
    out = _outside(fold)
    if real:
        out = np.append(out[2:], [1.0, 1.0])
    return torch.tensor(out[d], dtype=torch.float32, device=DEV)

@lru_cache(maxsize=None)
def _dilate():
    d = np.abs(WHERE[:, None] - WHERE[None]).max(-1)
    return torch.tensor(d <= 1, device=DEV)
FLAT = torch.tensor(WHERE, device=DEV)

def _ranked(a, jitter):
    return torch.round(a * 100000.0) / 100000.0 + jitter

def _cell(x):
    y = x + REACH
    return (y[..., 0] * N + y[..., 1]) * N + y[..., 2]

def _batch(fold, runs, p, seed, skip=()):
    ms, B = (p['measures'], len(runs))
    real, maps, gap = (p.get('refuse', p.get('real', False)), p.get('real_maps', p.get('real', False)), float(p.get('gap', 0.0)))
    libs = [library(fold, m, tuple(p['scales']), skip, maps, float(p.get('fall', 0.0))) for m in ms]
    T, H, R, where = (len(libs[0]), N ** 3, _reach_risk(fold, real), FLAT)
    past, owner = unknown(fold, len(p['scales']), skip) if maps and gap else (None, None)
    tabs = [[np.asarray(logs(v, m) * gain(m, v, skip) - level(m, v, p.get('level'), skip) + p.get('lift', 0.0), np.float32) for m in ms] for v, _ in runs]
    ctr, start = (np.array([G.center(v) for v, _ in runs]), np.array([a for _, a in runs]))
    ax = np.abs(WHERE)
    prior1 = torch.tensor((-p['tail'] * np.maximum(ax - p['soft'], 0)).sum(1), dtype=torch.float32, device=DEV)
    s = torch.zeros(len(ms), 4, B, T * H, device=DEV)
    t_i = c_i = None
    prior = prior1.repeat(T)[None].expand(B, -1)
    alive, x = (np.arange(B), np.zeros((B, 3), int))
    seen = torch.zeros(B, H, dtype=torch.bool, device=DEV)
    closed, refused = (torch.zeros(B, H, dtype=torch.bool, device=DEV), [0] * B)
    top, topc = (torch.full((B,), -1000000000.0, device=DEV), torch.zeros(B, dtype=torch.long, device=DEV))
    path, result = ([[] for _ in range(B)], [None] * B)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    jitter = torch.tensor(np.random.default_rng(seed).random(H) * 4e-06, dtype=torch.float32, device=DEV)
    for n in range(1, p['images'] + 1):
        pos = start[alive] + x
        bad = ((pos < -2) | (pos >= 2 * ctr[alive] + 3)).any(1)
        shut = ((pos < 0) | (pos > 2 * ctr[alive])).any(1) if real else np.zeros(len(pos), bool)
        if real:
            bad[:] = False
        for j in np.flatnonzero(bad):
            result[alive[j]] = (False, n - 1, 'left_area', tuple((int(a) for a in pos[j])), path[alive[j]])
        if bad.any():
            k = torch.tensor(np.flatnonzero(~bad), device=DEV)
            alive, x, pos, shut = (alive[~bad], x[~bad], pos[~bad], shut[~bad])
            s, prior, seen, closed, top, topc = (s[:, :, k], prior[k], seen[k], closed[k], top[k], topc[k])
            if t_i is not None:
                t_i, c_i = (t_i[k], c_i[k])
            if not len(alive):
                break
        b = len(alive)
        y = torch.tensor(np.array([[0.0 if o else tabs[a][k][tuple(q + 2)] for a, q, o in zip(alive, pos, shut)] for k in range(len(ms))], np.float32), device=DEV)
        for a, q in zip(alive, pos):
            path[a].append(tuple((int(i) for i in q)))
        xt = torch.tensor(x, device=DEV)
        here = _cell(xt)
        ok_img = torch.tensor(~shut, device=DEV)
        seen[torch.arange(b, device=DEV), here] = ok_img
        for j in np.flatnonzero(shut):
            refused[alive[j]] += 1
            if not p.get('limits', True):
                closed[j, here[j]] = True
                continue
            for axis in range(3):
                if pos[j][axis] < 0:
                    closed[j] |= where[:, axis] <= int(x[j][axis])
                elif pos[j][axis] > 2 * ctr[alive[j]][axis]:
                    closed[j] |= where[:, axis] >= int(x[j][axis])
        better = (y[0] > top) & ok_img
        top, topc = (torch.where(better, y[0], top), torch.where(better, here, topc))
        d = FAR + xt[:, None] - where[None]
        at = (d[..., 0] * W + d[..., 1]) * W + d[..., 2]
        logp = prior.clone()
        for k, lib in enumerate(libs):
            m = lib[:, at.reshape(-1)].reshape(T, b, H).permute(1, 0, 2).reshape(b, -1) if t_i is None else lib[t_i, at.gather(1, c_i)]
            r = y[k][:, None] - m
            var = p['noise'][k % len(p['noise'])] ** 2 + (p['grow'] * m) ** 2
            if past is not None:
                e = past[:, at.reshape(-1)][owner].reshape(T, b, H).permute(1, 0, 2).reshape(b, -1) if t_i is None else past[owner[t_i], at.gather(1, c_i)]
                var = var + (gap * e) ** 2
            q = 1 / var
            if real:
                f = ok_img[:, None].float()
                s[k, 0] += f * q
                s[k, 1] += f * r * q
                s[k, 2] += f * r * r * q
                s[k, 3] += f * 0.5 * torch.log(q)
            else:
                s[k, 0] += q
                s[k, 1] += r * q
                s[k, 2] += r * r * q
                s[k, 3] += 0.5 * torch.log(q)
            free = s[k, 0] + p['bias'] ** (-2)
            logp += p['temper'] * (s[k, 3] - 0.5 * torch.log(free) - 0.5 * (s[k, 2] - s[k, 1] ** 2 / free))
        if real:
            logp = logp.masked_fill(closed.repeat(1, T) if t_i is None else closed.gather(1, c_i), -torch.inf)
        w = torch.exp(logp - logp.max(1, keepdim=True).values)
        keep = KEEP.get(n)
        if keep and keep < w.shape[1]:
            w, i = torch.topk(w, keep, dim=1, sorted=False)
            if t_i is None:
                t_i, c_i = (i // H, i % H)
            else:
                t_i, c_i = (t_i.gather(1, i), c_i.gather(1, i))
            s = torch.stack([torch.stack([s[k, j].gather(1, i) for j in range(4)]) for k in range(len(ms))])
            prior = prior.gather(1, i)
        w = w / w.sum(1, keepdim=True)
        pc = w.reshape(b, T, H).sum(1) if t_i is None else torch.zeros(b, H, device=DEV).scatter_add_(1, c_i, w)
        ans = _ranked(pc, jitter).argmax(1)
        P = pc.gather(1, ans[:, None])[:, 0]
        rows = torch.arange(b, device=DEV)
        imaged = seen[rows, ans]
        for a, o, pp, im in zip(alive, ans.tolist(), P.tolist(), imaged.tolist()):
            path[a][-1] = (path[a][-1], tuple((int(i) for i in start[a] + WHERE[o])), pp, im)
        sure = (P >= p['stop']) & imaged
        if p.get('top'):
            sure &= topc == ans
        risk = pc @ R
        allowed = ~seen & ~closed & (risk <= p['risk'])
        force = torch.full((b,), -1, device=DEV)
        if p.get('sides') or p.get('rivals'):
            A = where[ans]
            if p.get('rivals'):
                o = torch.topk(pc.scatter(1, ans[:, None], -1.0), p['rivals'], dim=1).indices
                free = allowed.gather(1, o)
                first = free.float().argmax(1)
                force = torch.where(free.any(1), o[rows, first], force)
            else:
                best = torch.full((b,), -1.0, device=DEV)
                for axis in range(3):
                    e = torch.zeros(3, dtype=torch.long, device=DEV)
                    e[axis] = 1
                    side = []
                    for sg in (1, -1):
                        z = A + sg * e
                        ok = (z.abs() <= REACH).all(1)
                        i = _cell(z.clamp(-REACH, REACH))
                        side.append((i, ok & allowed[rows, i], ok & seen[rows, i], pc[rows, i]))
                    done1 = side[0][2] | side[1][2]
                    for j, (i, free, sn, pr) in enumerate(side):
                        want = free & ~done1 & (pr >= side[1 - j][3]) if p['sides'] == 'axis' else free
                        up = want & (pr > best)
                        force, best = (torch.where(up, i, force), torch.where(up, pr, best))
        stop = sure & (force < 0)
        if n == p['images']:
            stop[:] = True
            if p.get('top_last'):
                ans = topc
        for j in torch.nonzero(stop).flatten().tolist():
            final = tuple((int(i) for i in start[alive[j]] + WHERE[int(ans[j])]))
            result[alive[j]] = (final == tuple((int(i) for i in ctr[alive[j]])), n, 'answer', final, path[alive[j]])
        if bool(stop.all()):
            break
        nxt = torch.where(sure, force, torch.full_like(force, -1))
        unseen = torch.where(seen | closed, -1.0, pc)
        fav = _ranked(unseen, jitter).argmax(1)
        pick = p['pick']
        if pick == 'thompson':
            choice = torch.multinomial(torch.where(allowed, pc, 0.0) + 1e-12 * (~seen & ~closed), 1, generator=gen)[:, 0]
        elif pick == 'toptwo':
            rival = torch.multinomial(torch.where(allowed, pc, 0.0).scatter(1, ans[:, None], 0.0) + 1e-12 * (~seen & ~closed), 1, generator=gen)[:, 0]
            choice = torch.where(imaged, rival, ans)
        elif pick == 'map':
            choice = fav
        else:
            tops = torch.topk(_ranked(pc, jitter), p.get('around', 12), dim=1).indices
            near = _dilate()[tops].any(1) & ~seen & ~closed
            low = torch.where(near, risk, 9.0).min(1, keepdim=True).values
            near &= risk <= torch.clamp(low, min=p['risk'])
            K = int(near.sum(1).max())
            sc, cx = torch.topk(near.float() - 1e-06 * torch.arange(H, device=DEV), K, dim=1)
            valid = sc > 0.5
            h = min(p.get('guesses', 4000), w.shape[1])
            wh, i = torch.topk(w, h, dim=1)
            wh = torch.where(wh > wh[:, :1] * 1e-06, wh, 0.0)
            wh = wh / wh.sum(1, keepdim=True)
            th, ch = (i // H, i % H) if t_i is None else (t_i.gather(1, i), c_i.gather(1, i))
            value = torch.zeros(b, K, device=DEV)
            for k, lib in enumerate(libs):
                sh = s[k, 1].gather(1, i) / (s[k, 0].gather(1, i) + p['bias'] ** (-2))
                dx = FAR + where[cx][:, :, None] - where[ch][:, None]
                raw = lib[th[:, None].expand(-1, K, -1), (dx[..., 0] * W + dx[..., 1]) * W + dx[..., 2]]
                mu, va = (raw + sh[:, None], p['noise'][k % len(p['noise'])] ** 2 + (p['grow'] * raw) ** 2)
                if past is not None:
                    va = va + (gap * past[owner[th][:, None].expand(-1, K, -1), (dx[..., 0] * W + dx[..., 1]) * W + dx[..., 2]]) ** 2
                ww = wh[:, None]
                mean, m2 = ((ww * mu).sum(2), (ww * (va + mu * mu)).sum(2))
                total = (m2 - mean ** 2).clamp_min(1e-09)
                if pick in ('ei', 'ucb'):
                    if k == 0:
                        sd = total.sqrt()
                        if pick == 'ucb':
                            value = mean + p.get('beta', 1.0) * sd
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
                if pick == 'info':
                    w2 = g.scatter_add(2, cc, ww * (va + mu * mu))
                    vc = (w2 / wc.clamp_min(1e-12) - (wm / wc.clamp_min(1e-12)) ** 2).clamp_min(1e-06)
                    value = value + 0.5 * torch.log(total) - 0.5 * (wc * torch.log(vc)).sum(2)
                else:
                    value = value + (between - mean ** 2) / (m2 - between).clamp_min(1e-09)
            choice = cx[rows, torch.where(valid, _ranked(value, jitter[cx]), -1000000000.0).argmax(1)]
            if pick == 'mix':
                choice = torch.where((P >= p['switch']) & ~imaged, fav, choice)
        nxt = torch.where(nxt >= 0, nxt, choice)
        go = torch.nonzero(~stop).flatten()
        alive = alive[(~stop).cpu().numpy()]
        x = WHERE[nxt[go].cpu().numpy()]
        s, prior, seen, closed, top, topc = (s[:, :, go], prior[go], seen[go], closed[go], top[go], topc[go])
        if t_i is not None:
            t_i, c_i = (t_i[go], c_i[go])
    return [(*r, k) for r, k in zip(result, refused)]

@torch.no_grad()
def play(starts, params, batch=12, seed=0):
    p = {**DEFAULTS, **params}
    out, by = ([None] * len(starts), {})
    for i, (v, at) in enumerate(starts):
        by.setdefault((G.fold_of(v), same_day(v) if p.get('skip_day') else ()), []).append(i)
    for (fold, skip), idx in sorted(by.items()):
        for k in range(0, len(idx), batch):
            part = idx[k:k + batch]
            for i, r in zip(part, _batch(fold, [(starts[i][0], tuple(starts[i][1])) for i in part], p, seed + k, skip)):
                out[i] = r
    return out
_s = np.frombuffer(__import__('base64').b64decode(D['st']), np.uint16).reshape(40, 16)
ST = {v: [tuple((int(i) for i in np.unravel_index(int(k), SH[v]))) for k in _s[j]] for j, v in enumerate(VS)}
RLS, RLN, NUM, PRICE = (np.array(D['rls']), np.array(D['rln']), np.arange(1, 41), 0.01)
OUT = Path(os.environ.get('OUTJ', '/marimo/search_results.jsonl'))
BATCH = int(os.environ.get('BATCH', '160'))
GROUPS = {'all': NUM > 0, '1-13': NUM <= 13, '14-40': NUM >= 14, 'no 14,16,17': ~np.isin(NUM, (14, 16, 17))}
key = lambda q: json.dumps(q, sort_keys=True)
_c = {}
if OUT.is_file():
    for l in OUT.open():
        r = json.loads(l)
        _c[r['cfg'], r['rung']] = r

def run(q, rung):
    k = (key(q), rung)
    if k not in _c:
        a, b = {'A': (0, 4), 'B': (4, 16)}[rung]
        S = [(v, s) for v in VS for s in ST[v][a:b]]
        R = play(S, q, batch=BATCH)
        r = dict(cfg=k[0], rung=rung, ok=[int(x[0]) for x in R], n=[x[1] for x in R], out=[x[5] for x in R])
        with OUT.open('a') as f:
            f.write(json.dumps(r) + '\n')
        _c[k] = r
    return _c[k]

def table(q, rungs='AB'):
    return np.concatenate([np.stack([np.array(r[k], float).reshape(40, -1) for k in ('ok', 'n', 'out')], -1) for r in (run(q, x) for x in rungs)], 1).mean(1)
net = lambda t: t[:, 0] - PRICE * t[:, 1]

def ci(d, n=4000):
    return np.percentile(d[np.random.default_rng(0).integers(40, size=(n, 40))].mean(1), [2.5, 97.5])

def line(name, t, base=None):
    s = f'{name:26s} ' + ' | '.join((f'{g} {100 * t[m, 0].mean():.1f}/{t[m, 1].mean():.1f}' for g, m in GROUPS.items()))
    if base is not None:
        e = net(t) - net(base)
        lo, hi = ci(e)
        s += f' | net {100 * e.mean():+.1f} ({100 * lo:+.0f} to {100 * hi:+.0f})'
    return s

def nested(T):
    ks = list(T)
    N = np.stack([net(T[k]) for k in ks])
    out = np.zeros((40, 3))
    c = []
    for f in range(5):
        i = int(N[:, FOLD != f].mean(1).argmax())
        c.append(ks[i])
        out[FOLD == f] = T[ks[i]][FOLD == f]
    return (out, c, float(np.mean([N[ks.index(k)][FOLD != f].mean() - N[ks.index(k)][FOLD == f].mean() for f, k in enumerate(c)])))
BASE = dict(real=True, limits=False, risk=2.0, fall=0.2, level='train')

def quality():
    with np.load(NBANK / 'vol_01.npz') as z:
        ms = [k for k in z.files if k not in ('tiles', 'lmin2_var', 'lmin2_mean')]
    rows = []
    for m in ms:
        r = []
        for v in VS:
            f = logs(v, m)[2:-2, 2:-2, 2:-2]
            c = tuple((int(a) for a in G.center(v)))
            nb = [tuple(np.add(c, e)) for e in np.vstack([np.eye(3, dtype=int), -np.eye(3, dtype=int)])]
            r.append((f[c] >= f.max(), all((f[c] > f[n] for n in nb)), int((f > f[c]).sum()) + 1))
        r = np.array(r, float)
        rows.append((m, r[:, 0].mean(), r[:13, 0].mean(), r[13:, 0].mean(), r[:, 1].mean(), np.median(r[:, 2])))
    rows.sort(key=lambda t: -t[1])
    print('measure (brightness divided out): best setting is the top score, all | 1-13 | 14-40 | beats its 6 neighbours', flush=True)
    for m, *r in rows:
        print(f'{m:11s} {100 * r[0]:3.0f}% | {100 * r[1]:3.0f}% | {100 * r[2]:3.0f}% | {100 * r[3]:3.0f}%', flush=True)
    json.dump(rows, open('/marimo/measure_quality_bright.json', 'w'))
    return [m for m, *_ in rows]

def rank(names, show=99):
    b = table({**BASE, 'measures': ['lmin'], 'lift': 3.0})
    print(line('lmin lift 3', b), flush=True)
    T = {}
    for m in names:
        for lift in (0.0, 3.0, 6.0):
            T[m, lift] = table({**BASE, 'measures': m.split(','), 'lift': lift})
    best = {m: max((0.0, 3.0, 6.0), key=lambda l: net(T[m, l]).mean()) for m in names}
    for m in sorted(names, key=lambda m: -net(T[m, best[m]]).mean())[:show]:
        print(line(f'{m} lift {best[m]:.0f}', T[m, best[m]], b), flush=True)
    return T

def tops(T, k):
    ks = list(T)
    N = np.stack([net(T[q]) for q in ks])
    out = []
    for f in range(5):
        got = []
        for i in np.argsort(-N[:, FOLD != f].mean(1)):
            if ks[i][0] not in got:
                got.append(ks[i][0])
            if len(got) == k:
                break
        out += [g for g in got if g not in out]
    return out

def full(qs, name):
    qs = qs if isinstance(qs, list) else [qs] * 5
    t = {}
    right = {}
    imgs = {}
    out = {}
    for k in {key(q) for q in qs}:
        S = [(v, tuple((int(i) for i in a))) for v in VS if key(qs[G.fold_of(v)]) == k for a in np.ndindex(*SH[v])]
        for (v, _), r in zip(S, play(S, json.loads(k), batch=BATCH)):
            t.setdefault(v, []).append((r[0], r[1], r[5]))
            right.setdefault(v, []).append(str(int(r[0])))
            imgs.setdefault(v, []).append(r[1])
    a = np.array([np.mean(np.array(t[v], float), 0) for v in VS])
    print(line(name + ' FULL', a), sum(map(len, t.values())), 'starts', flush=True)
    with open('/marimo/search_full.jsonl', 'a') as f:
        f.write(json.dumps(dict(name=name, cfg=qs, table=a.tolist(), right={v: ''.join(right[v]) for v in VS}, images=imgs)) + '\n')
    return a

def tuner(tag, n1, n2, specs, fix):
    from sklearn.ensemble import RandomForestRegressor
    SP = [s.split(',') for s in specs]
    PK = ['mix'] * 6 + ['ei'] * 2 + ['ucb', 'spread', 'info', 'toptwo', 'thompson']
    rng = np.random.default_rng(int.from_bytes(tag.encode()[:4], 'little'))
    ch = lambda *a: a[int(rng.integers(len(a)))]

    def draw():
        q = dict(measures=ch(*SP), noise=[ch(0.03, 0.05, 0.07, 0.1, 0.15)], grow=ch(0.07, 0.1, 0.15, 0.2, 0.3), temper=ch(0.3, 0.4, 0.5, 0.7, 1.0), tail=ch(1.5, 3.0, 5.0), soft=ch(3.0, 4.0), bias=ch(0.5, 1.0, 2.0), scales=ch([1.0], [0.75, 1.0, 1.33], [0.6, 0.85, 1.2, 1.6]), pick=ch(*PK), stop=ch(0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95), sides=ch(None, 'axis', 'axis', 'all'), top=ch(True, False), gap=ch(0.0, 0.0, 0.05, 0.1, 0.2), fall=ch(0.0, 0.1, 0.2, 0.4), lift=ch(0.0, 0.0, 3.0, 6.0), risk=ch(2.0, 0.3, 0.3, 0.05))
        if q['pick'] == 'mix':
            q['switch'] = ch(0.2, 0.35, 0.5, 0.7)
        if q['pick'] == 'ucb':
            q['beta'] = ch(0.5, 1.0, 2.0)
        return {**{k: v for k, v in q.items() if v is not None}, **fix}

    def feat(q):
        return [float(q['measures'] == s) for s in SP] + [q['noise'][0], q['grow'], q['temper'], q['tail'], q['soft'], q['bias'], len(q['scales']), max(q['scales']), q['stop'], q.get('switch', -1), q.get('beta', 0), float(q['top']), q['gap'], q['fall'], q['lift'], q['risk']] + [float(q['pick'] == p) for p in dict.fromkeys(PK)] + [float(q.get('sides') == s) for s in ('axis', 'all')]
    first = dict(noise=[0.1], grow=0.15, temper=0.5, tail=3.0, soft=4.0, bias=1.0, scales=[0.75, 1.0, 1.33], pick='mix', stop=0.8, switch=0.5, top=False, gap=0.0, fall=0.2, lift=3.0, risk=2.0, **fix)
    C = [{**first, 'measures': s, **x} for s in SP for x in ({}, {'sides': 'axis'})] + [draw() for _ in range(n1)]
    Q = {key(q): q for q in C}
    t0 = time.time()

    def rungA(cs):
        o = {}
        for i, q in enumerate(cs):
            o[key(q)] = table(q, 'A')
            if i % 25 == 24:
                print(tag, i + 1, 'of', len(cs), f'{(time.time() - t0) / 60:.0f} min', flush=True)
        return o

    def promote(A, top):
        ks = list(A)
        N = np.stack([net(A[k]) for k in ks])
        return {ks[i] for f in range(5) for i in np.argsort(-N[:, FOLD != f].mean(1))[:top]}
    A = rungA(C)
    base = table(C[0])
    print(line('untuned', base), flush=True)
    T = {k: table(Q[k]) for k in promote(A, 6) | {key(C[0]), key(C[1])}}
    o, c, g = nested(T)
    print(line(f'random ({len(C)})', o, base), 'gap', round(100 * g, 1), flush=True)
    ks = list(A)
    X = np.array([feat(Q[k]) for k in ks])
    Y = np.stack([net(A[k]) for k in ks])
    new = []
    for f in range(5):
        m = RandomForestRegressor(300, min_samples_leaf=2, random_state=f, n_jobs=2).fit(X, Y[:, FOLD != f].mean(1))
        P = [draw() for _ in range(3000)]
        tr = np.stack([e.predict(np.array([feat(q) for q in P])) for e in m.estimators_])
        new += [P[i] for i in np.argsort(-(tr.mean(0) + 0.5 * tr.std(0)))[:n2 // 5]]
    for q in new:
        Q[key(q)] = q
    A.update(rungA(new))
    T.update({k: table(Q[k]) for k in promote(A, 6)})
    o, c, g = nested(T)
    print(line(f'+ model ({len(new)})', o, base), 'gap', round(100 * g, 1), flush=True)
    json.dump(dict(chosen=c, table=o.tolist(), base=base.tolist(), gap=g), open(f'/marimo/tuned_{tag}.json', 'w'))
    for f, k in enumerate(c):
        print('fold', f, k, flush=True)
    return [Q[k] for k in c]

def everything():
    t0 = time.time()
    say = lambda m: print(f'=== {m} ({(time.time() - t0) / 60:.0f} min)', flush=True)
    ms = quality()
    say('searches with one measure')
    T = rank(['lmin'] + [m for m in ms if m != 'lmin2'])
    a = tops(T, 5)
    say('pairs of ' + ' '.join(a))
    pairs = [f'{x},{y}' for i, x in enumerate(a) for y in a[i + 1:]][:28]
    P = rank(pairs + [q.replace(',', '+') for q in pairs[:10]], 20)
    U = {**T, **P}
    specs = tops(U, 4)
    specs = (['lmin'] if 'lmin' not in specs else []) + specs
    say('tuning with ' + ' | '.join(specs))
    Q = tuner('best', 300, 150, specs, dict(real=True, limits=False, level='train'))
    say('full benchmark')
    cur = {**BASE, 'measures': ['lmin'], 'level': 'train', 'lift': 3.0}
    full(Q, 'strict corrected tuned per fold')
    full(cur, 'strict corrected lmin stop 80')
    full({**cur, 'stop': 0.9}, 'strict corrected lmin stop 90')
    full([{**q, 'skip_day': True} for q in Q], 'strict corrected tuned, no same-day maps')
    full({**cur, 'limits': True}, 'limits corrected lmin stop 80')
    full({**cur, 'limits': True, 'stop': 0.9}, 'limits corrected lmin stop 90')
    raw = {**cur, 'measures': ['raw_lmin2']}
    full(raw, 'strict raw lmin stop 80')
    full({**raw, 'stop': 0.9}, 'strict raw lmin stop 90')
    full({**raw, 'limits': True}, 'limits raw lmin stop 80')
    full({**raw, 'limits': True, 'stop': 0.9}, 'limits raw lmin stop 90')
    say('all done')
if __name__ == '__main__':
    exec(sys.argv[1]) if len(sys.argv) > 1 else everything()