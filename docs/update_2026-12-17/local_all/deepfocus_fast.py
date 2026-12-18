"""Faster drop-in for ``python -m baselines.deepfocus_style --arms pair``.

Same model, optimizer, schedule, loss, augmentation, random sampling order, step count,
checkpoint format and output files. The only change is where batches are built: all frames
(about 12 GB as uint8) sit in GPU memory, so a step no longer reads images from disk.
Resumes from the original script's checkpoint.pt, and the other way round.

Run from the repository root:
    python deepfocus_fast.py --folds 0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.getcwd())

from baselines import bench, frames_open  # noqa: E402
from baselines.deepfocus_style import (  # noqa: E402
    BATCH,
    CROP,
    CURVE_EVERY,
    N_CONSENSUS,
    augment,
    build_model,
    samples,
)
from baselines.tables import load_table  # noqa: E402

ARM = "pair"


class Frames:
    """All frames of the given volumes as one uint8 tensor on the device."""

    def __init__(self, grids, shapes, margin, dev):
        import torch

        self.torch, self.dev, self.margin = torch, dev, margin
        self.ext = {g: tuple(s + 2 * margin for s in shapes[g]) for g in grids}
        self.first, n = {}, 0
        for g in grids:
            self.first[g] = n
            n += int(np.prod(self.ext[g]))
        self.h, self.w = frames_open.load(grids[0]).shape[-2:]
        self.data = torch.empty((n, self.h, self.w), dtype=torch.uint8, device=dev)
        for g in grids:
            a = np.array(frames_open.load(g))
            if a.shape[:3] != self.ext[g]:
                raise ValueError(f"{g}: frames {a.shape[:3]} != padded shape {self.ext[g]}")
            k = int(np.prod(self.ext[g]))
            self.data[self.first[g]:self.first[g] + k] = torch.from_numpy(a.reshape(k, self.h, self.w))
        self.span = torch.arange(CROP, device=dev)

    def index(self, g, src):
        """Positions in ``data`` of one sample's source frames."""
        return [
            self.first[g] + int(np.ravel_multi_index(tuple(a + self.margin for a in q), self.ext[g]))
            for q in src
        ]

    def batch(self, index, tops, lefts):
        """Same values as np.stack([deepfocus_style.stack(...)]) for these samples and crops."""
        t = self.torch
        index = t.as_tensor(np.asarray(index), device=self.dev)
        rows = t.as_tensor(np.asarray(tops), device=self.dev)[:, None] + self.span
        cols = t.as_tensor(np.asarray(lefts), device=self.dev)[:, None] + self.span
        x = self.data[index[:, :, None, None], rows[:, None, :, None], cols[:, None, None, :]]
        return ((x.float() - 128.0) / 128.0)[:, None]


def mean_error(model, frames, index, target, h, w) -> float:
    import torch

    top, left = (h - CROP) // 2, (w - CROP) // 2
    model.eval()
    err = 0.0
    with torch.no_grad():
        for i in range(0, len(index), 64):
            idx = index[i:i + 64]
            out = model(frames.batch(idx, [top] * len(idx), [left] * len(idx))).cpu().numpy()
            err += float(np.abs(out - target[i:i + 64]).mean(1).sum())
    model.train()
    return err / len(index)


def train_and_predict(fold: dict, steps: int, seed: int) -> dict:
    import torch

    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    rng = np.random.default_rng(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("no GPU is available")
    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(seed)
    B = bench.active()
    M = int(B.area_margin)
    grids = list(fold["train"]) + list(fold["val"])
    shapes = {g: tuple(int(s) for s in load_table(g)["grid_shape"]) for g in grids}
    t0 = time.time()
    frames = Frames(grids, shapes, M, dev)
    h, w = frames.h, frames.w
    print(f"fold {fold['fold']}: {len(frames.data)} frames on the GPU in {time.time() - t0:.0f}s", flush=True)

    items = {g: samples(ARM, shapes[g], M) for g in grids}
    index = {g: np.array([frames.index(g, s[1]) for s in items[g]]) for g in grids}
    target = {g: np.stack([s[2] for s in items[g]]) for g in grids}
    train_index = np.concatenate([index[g] for g in fold["train"]])
    train_target = np.concatenate([target[g] for g in fold["train"]])
    inside = {
        g: np.array([all(0 <= a < n for a, n in zip(s[0], shapes[g])) for s in items[g]]) for g in fold["val"]
    }
    held_index = np.concatenate([index[g][inside[g]] for g in fold["val"]])
    held_target = np.concatenate([target[g][inside[g]] for g in fold["val"]])
    n_train = len(train_index)
    some = np.random.default_rng(seed).choice(n_train, min(4000, n_train), replace=False)
    zero = {
        "train": float(np.mean(np.abs(train_target).mean(1))),
        "held_out": float(np.mean(np.abs(held_target).mean(1))),
    }

    model = build_model(2).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.5e-4)
    sched = torch.optim.lr_scheduler.StepLR(opt, 2000, 0.99)
    loss_fn = torch.nn.L1Loss()
    log, curve, first = [], [], 0
    out_dir = B.deepfocus_dir / ARM / f"fold{fold['fold']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / "checkpoint.pt"
    if ckpt.is_file():
        c = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        rng.bit_generator.state = c["np_rng"]
        gen.set_state(c["gen"].cpu())
        log, curve, first = c["log"], c["curve"], c["step"]
        print(f"resumed at step {first}", flush=True)

    model.train()
    run = torch.zeros((), dtype=torch.float64, device=dev)
    mark = time.time()
    for step in range(first, steps):
        # The random draws happen in the same order as in deepfocus_style.
        pick, tops, lefts = rng.integers(n_train, size=BATCH), [], []
        for _ in range(BATCH):
            tops.append(int(rng.integers(0, h - CROP + 1)))
            lefts.append(int(rng.integers(0, w - CROP + 1)))
        x = augment(frames.batch(train_index[pick], tops, lefts), gen)
        loss = loss_fn(model(x), torch.as_tensor(train_target[pick], device=dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        run += loss.detach()
        done = step + 1
        if done % 1000 == 0:
            log.append({"step": done, "train_l1_steps": float(run) / 1000})
            run.zero_()
            if done % 5000 == 0 or done == first + 1000:
                rate = (1000 if done == first + 1000 else 5000) / (time.time() - mark)
                print(f"step {done}: {rate:.0f} steps/s, {(steps - done) / rate / 3600:.1f} h left", flush=True)
            if done % 5000 == 0:
                mark = time.time()
        if done % CURVE_EVERY == 0:
            curve.append(
                {
                    "step": done,
                    "lr": sched.get_last_lr()[0],
                    "train_mae_steps": mean_error(model, frames, train_index[some], train_target[some], h, w),
                    "held_out_mae_steps": mean_error(model, frames, held_index, held_target, h, w),
                }
            )
            tmp = ckpt.with_suffix(".partial")
            torch.save(
                {
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "np_rng": rng.bit_generator.state,
                    "gen": gen.get_state(),
                    "log": log,
                    "curve": curve,
                    "step": done,
                },
                tmp,
            )
            os.replace(tmp, ckpt)
            (out_dir / "train_progress.json").write_text(
                json.dumps(
                    {
                        "fold": fold["fold"],
                        "arm": ARM,
                        "steps": steps,
                        "predict_zero_mae_steps": zero,
                        "train_log": log,
                        "curve": curve,
                    },
                    indent=1,
                ),
                encoding="utf-8",
            )
            print(json.dumps(curve[-1]), flush=True)
            mark = time.time()

    model.eval()
    crops = [
        tuple(int(v) for v in np.random.default_rng(i).integers(0, h - CROP + 1, size=2))
        for i in range(N_CONSENSUS)
    ]
    val_err = []
    with torch.no_grad():
        for g in grids:
            pred = np.full(frames.ext[g] + (3,), np.nan, np.float32)
            for i in range(0, len(items[g]), 64):
                idx = index[g][i:i + 64]
                acc = 0
                for top, left in crops:
                    acc = acc + model(frames.batch(idx, [top] * len(idx), [left] * len(idx))).cpu().numpy()
                for (gi, _, _), pv in zip(items[g][i:i + 64], acc / len(crops)):
                    pred[tuple(a + M for a in gi)] = pv
            np.savez_compressed(out_dir / f"{g}.npz", pred=pred, margin=M, grid_shape=np.asarray(shapes[g]))
            if g in fold["val"]:
                s = shapes[g]
                got = pred[M:M + s[0], M:M + s[1], M:M + s[2]].reshape(-1, 3)
                want = np.array([[n // 2 - i for n, i in zip(s, idx)] for idx in np.ndindex(*s)], np.float32)
                val_err.append(float(np.nanmean(np.abs(got - want))))
    info = {
        "fold": fold["fold"],
        "arm": ARM,
        "steps": steps,
        "seed": seed,
        "train_samples": n_train,
        "train_log": log,
        "curve": curve,
        "predict_zero_mae_steps": zero,
        "val_mean_abs_error_steps_grid_points": float(np.mean(val_err)),
        "implementation": "deepfocus_fast.py (frames held on the GPU)",
    }
    (out_dir / "train_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    for fold in bench.active().plan()["folds"]:
        if fold["fold"] in args.folds:
            info = train_and_predict(fold, args.steps, args.seed)
            print(f"finished fold {fold['fold']}: {info['val_mean_abs_error_steps_grid_points']:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
