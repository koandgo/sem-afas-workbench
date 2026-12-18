"""Trained image models for the two agent roles of ``baselines.agentic_bo``.

One small CNN per cross-validation fold turns an image into 32 numbers and feeds two heads:

* grader: a single focus score per image; P(a better than b) = sigmoid(score_a - score_b).
* advisor: from the start image and one probe per knob (the images ``agentic_bo`` always
  takes first), the mean and sd of the optimum's offset from the start.

Trained on the fold's 32 training samples only; predictions are saved for its 8 held-out ones.

    python -m baselines.agent_net --steps 6000        # all folds, needs a GPU
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from baselines import bench, frames_open  # noqa: E402

CROP, EMB, GROUPS, EXTRA = 256, 32, 16, 4


def out_dir(fold: int) -> Path:
    return bench.active().root / "agent_net" / f"fold{fold}"


def build():
    import torch
    from torch import nn

    def block(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, 2, 1, bias=False), nn.GroupNorm(8, b), nn.ReLU(),
                             nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.GroupNorm(8, b), nn.ReLU())

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            # Full-resolution first layer: focus lives in the finest detail.
            self.body = nn.Sequential(nn.Conv2d(1, 16, 5, 1, 2), nn.ReLU(), block(16, 32), block(32, 64),
                                      block(64, 96), block(96, 128))
            self.emb = nn.Linear(256, EMB)
            self.score = nn.Linear(EMB, 1)
            self.advise = nn.Sequential(nn.Linear(4 * EMB + 3, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 6))

        def encode(self, x):
            x = x - x.mean((-1, -2), keepdim=True)
            x = x / (x.std((-1, -2), keepdim=True) + 1e-3)
            h = self.body(x)
            return torch.tanh(self.emb(torch.cat((h.mean((-1, -2)), h.std((-1, -2))), 1)))

        def belief(self, e, signs):
            """e: (n, 4, EMB) start + probes; signs: (n, 3). Returns mean and log sd of the offset."""
            m = self.advise(torch.cat((e.flatten(1), signs), 1))
            return m[:, :3], m[:, 3:].clamp(-1.0, 1.8)

    return Net()


def augment(x):
    """Per-image contrast, gamma and noise changes, which carry no focus information."""
    import torch

    n = (x.shape[0], 1, 1, 1)
    r = lambda: torch.rand(n, device=x.device)
    x = x.clamp_min(0) ** torch.exp(0.4 * (r() - 0.5))
    return x * (0.7 + 0.6 * r()) + 0.04 * r() * torch.randn_like(x)


def predict(net, frames, shape, M, dev):
    """Scores and embeddings for every position of one sample, averaged over five crops."""
    import torch

    ext = tuple(s + 2 * M for s in shape)
    flat = frames.reshape(-1, *frames.shape[-2:])
    k = flat.shape[-1] - CROP
    crops = [(0, 0), (0, k), (k, 0), (k, k), (k // 2, k // 2)]
    out = []
    with torch.no_grad():
        for i in range(0, len(flat), 128):
            x = flat[i:i + 128, None].to(dev).float() / 255
            out.append(sum(net.encode(x[..., t:t + CROP, l:l + CROP]) for t, l in crops) / len(crops))
    e = torch.cat(out)
    return net.score(e).detach().reshape(ext).cpu().numpy(), e.reshape(*ext, EMB).cpu().numpy()


def evaluate(net, fold, frames, shapes, M, dev, save=None):
    import torch

    rng, one, rand, err, zero = np.random.default_rng(0), [], [], [], []
    for g in fold["val"]:
        score, emb = predict(net, frames[g], shapes[g], M, dev)
        c = np.array(shapes[g]) // 2 + M
        best = score[tuple(c)]
        one += [best > score[tuple(c + d)] for d in np.vstack((np.eye(3, dtype=int), -np.eye(3, dtype=int)))]
        pts = np.array(list(np.ndindex(*shapes[g]))) + M
        a, b = pts[rng.integers(len(pts), size=(2, 400))]
        da, db = np.abs(a - c).sum(1), np.abs(b - c).sum(1)
        k = da != db
        rand += list((score[tuple(a[k].T)] > score[tuple(b[k].T)]) == (da[k] < db[k]))
        s = pts[rng.integers(len(pts), size=200)]
        sg = rng.choice((-1, 1), size=(len(s), 3))
        e = np.stack([emb[tuple(s.T)]] + [emb[tuple((s + np.eye(3, dtype=int)[j] * sg[:, j:j + 1]).T)] for j in range(3)], 1)
        with torch.no_grad():
            mu, _ = net.belief(torch.as_tensor(e, device=dev), torch.as_tensor(sg, device=dev).float())
        err += list(np.abs(mu.cpu().numpy() - (c - s)).mean(1))
        zero += list(np.abs(c - s).mean(1))
        if save is not None:
            np.savez_compressed(save / f"{g}.npz", score=score, emb=emb.astype(np.float32), margin=M,
                                grid_shape=np.asarray(shapes[g]))
    return {"one_step_acc": float(np.mean(one)), "random_pair_acc": float(np.mean(rand)),
            "advisor_error": float(np.mean(err)), "predict_zero_error": float(np.mean(zero))}


def train(fold: dict, frames: dict, shapes: dict, M: int, steps: int, seed: int, dev: str) -> dict:
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed + fold["fold"])
    rng = np.random.default_rng(seed + fold["fold"])
    net = build().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.1)
    eye, log, t0 = np.eye(3, dtype=int), [], time.time()
    d = out_dir(fold["fold"])
    d.mkdir(parents=True, exist_ok=True)
    for step in range(steps):
        x, dist, target, signs = [], [], [], []
        for g in rng.choice(fold["train"], GROUPS):
            shape = np.array(shapes[g])
            c = shape // 2
            s = np.array([rng.integers(n) for n in shape])
            sg = rng.choice((-1, 1), size=3)
            near = [np.zeros(3, int)] + [rng.integers(-2, 3, size=3) for _ in range(EXTRA - 1)]
            pos = np.array([s, *(s + eye[j] * sg[j] for j in range(3)), *(np.clip(c + q, 0, shape - 1) for q in near)])
            f = frames[g]
            t, l = rng.integers(0, f.shape[-1] - CROP + 1, size=2)
            i = torch.as_tensor((pos + M).T, device=f.device)
            x.append(f[i[0], i[1], i[2], t:t + CROP, l:l + CROP])
            dist.append(np.abs(pos - c).sum(1))
            target.append(c - s)
            signs.append(sg)
        x = augment(torch.cat(x)[:, None].to(dev).float() / 255)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            e = net.encode(x)
        e = e.float().reshape(GROUPS, -1, EMB)
        score = net.score(e)[..., 0]
        gap = torch.as_tensor(np.array(dist), device=dev).float()
        gap = gap[:, None, :] - gap[:, :, None]  # > 0: first image is nearer best focus
        logit = score[:, :, None] - score[:, None, :]
        rank = (F.softplus(-logit) * gap.clamp(0, 2)).sum() / gap.clamp(0, 2).sum()
        mu, ls = net.belief(e[:, :4], torch.as_tensor(np.array(signs), device=dev).float())
        y = torch.as_tensor(np.array(target), device=dev).float()
        nll = (0.5 * ((y - mu) / ls.exp()) ** 2 + ls).mean()
        loss = rank + 0.3 * nll
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % max(1, steps // 4) == 0:
            net.eval()
            log.append({"fold": fold["fold"], "step": step + 1, "rank_loss": float(rank), "advisor_nll": float(nll),
                        **evaluate(net, fold, frames, shapes, M, dev, d if step + 1 == steps else None),
                        "seconds": round(time.time() - t0)})
            net.train()
            print(json.dumps(log[-1]), flush=True)
    torch.save(net.state_dict(), d / "net.pt")
    (d / "info.json").write_text(json.dumps({"steps": steps, "seed": seed, "log": log}, indent=1), encoding="utf-8")
    return log[-1]


class _Saved:
    def __init__(self, fold: int, grid_id: str):
        with np.load(out_dir(fold) / f"{grid_id}.npz") as z:
            self.score, self.emb, self.M = z["score"], z["emb"], int(z["margin"])
        self.fold = fold

    def at(self, array, pos):
        return array[tuple(int(v) + self.M for v in pos)]


class NetGrader(_Saved):
    def compare(self, a, b) -> float:
        return float(1 / (1 + np.exp(self.at(self.score, b) - self.at(self.score, a))))


class NetAdvisor(_Saved):
    """Belief from the start and its three probes; needs no extra images."""

    latest = None

    def belief(self, visited):
        import torch

        if self.latest is None:
            net = build()
            net.load_state_dict(torch.load(out_dir(self.fold) / "net.pt", map_location="cpu", weights_only=True))
            net.eval()
            v = np.asarray(visited[:4])
            signs = (v[1:] - v[0]).diagonal()
            with torch.no_grad():
                mu, ls = net.belief(torch.as_tensor(np.stack([self.at(self.emb, p) for p in v]))[None],
                                    torch.as_tensor(signs.copy())[None].float())
            self.latest = v[0] + mu[0].numpy(), ls[0].exp().numpy()
        return self.latest


def main(argv=None) -> int:
    import torch

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--folds", nargs="*", type=int, default=None)
    p.add_argument("--grids", nargs="*", default=None, help="restrict samples (quick tests only)")
    args = p.parse_args(argv)
    from baselines.tables import load_table

    B, dev = bench.active(), "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    folds = [f for f in B.plan()["folds"] if args.folds is None or f["fold"] in args.folds]
    if args.grids:
        folds = [{**f, **{k: [g for g in f[k] if g in args.grids] for k in ("train", "val")}} for f in folds]
    grids = sorted({g for f in folds for k in ("train", "val") for g in f[k]})
    frames = {g: torch.from_numpy(np.array(frames_open.load(g))).to(dev) for g in grids}
    shapes = {g: tuple(int(s) for s in load_table(g)["grid_shape"]) for g in grids}
    print(f"{len(grids)} samples on {dev}", flush=True)
    last = [train(f, frames, shapes, int(B.area_margin), args.steps, args.seed, dev) for f in folds]
    print("mean over folds:", {k: round(float(np.mean([r[k] for r in last])), 3) for k in
                               ("one_step_acc", "random_pair_acc", "advisor_error", "predict_zero_error")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
