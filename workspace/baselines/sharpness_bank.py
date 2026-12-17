"""A bank of candidate sharpness measures, computed on every recorded frame and on the 2-step margin.

Families: weakest-direction gradient energy (the RL agent's signal) at several blurs and with
pixel noise cancelled, second derivatives, difference-of-Gaussian bands, directional Fourier
power, single-image Fourier ring correlation, variograms, SIFT keypoints, and tile statistics.
Every measure uses one image only. Saves ``outputs/baselines/bank/<sample>.npz``.
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
OUT = REPO / "outputs/baselines/bank"
TILES = 6


@lru_cache(maxsize=4)
def _polar(n):
    """Radius, one of 12 directions, and a Hann window for an n x n half-plane transform."""
    y, x = np.meshgrid(np.fft.fftfreq(n, 1 / n), np.arange(n // 2 + 1), indexing="ij")
    win = np.outer(np.hanning(n), np.hanning(n)).astype(np.float32)
    return np.hypot(y, x), np.floor(np.mod(np.arctan2(y, x), np.pi) / np.pi * 12).astype(int) % 12, win


def _keypoints(stack):
    """SIFT's detector: extrema of the difference-of-Gaussian stack that are strong and not on edges."""
    import cv2

    D, k, found = [b - a for a, b in zip(stack, stack[1:])], np.ones((3, 3), np.uint8), []
    hi, lo = [cv2.dilate(d, k) for d in D], [cv2.erode(d, k) for d in D]
    for i in range(1, len(D) - 1):
        d, peak = D[i], np.maximum(np.maximum(hi[i - 1], hi[i]), hi[i + 1])
        pit = np.minimum(np.minimum(lo[i - 1], lo[i]), lo[i + 1])
        y, x = np.nonzero(((d >= peak) & (d > 1.7)) | ((d <= pit) & (d < -1.7)))
        ok = (y > 0) & (x > 0) & (y < d.shape[0] - 1) & (x < d.shape[1] - 1)
        y, x = y[ok], x[ok]
        xx, yy = d[y, x + 1] + d[y, x - 1] - 2 * d[y, x], d[y + 1, x] + d[y - 1, x] - 2 * d[y, x]
        xy = (d[y + 1, x + 1] - d[y + 1, x - 1] - d[y - 1, x + 1] + d[y - 1, x - 1]) / 4
        det = xx * yy - xy ** 2
        found.append(np.abs(d[y, x])[(det > 0) & ((xx + yy) ** 2 < 12.1 * det)])
    return found


def _eig(xx, xy, yy):
    half, root = (xx + yy) / 2, np.sqrt(((xx - yy) / 2) ** 2 + xy ** 2)
    return half - root, half + root


def bank(img: np.ndarray) -> tuple[dict[str, float], np.ndarray]:
    """{name: value} and the weakest-direction gradient energy on a 6 x 6 grid of tiles."""
    import cv2
    from scipy.fft import rfft2

    f, out = img.astype(np.float32), {}
    var, mean = float(f.var()), float(f.mean())
    for s in (1.0, 1.5, 2.0, 3.0, 4.0, 6.0):
        b = cv2.GaussianBlur(f, (0, 0), s)
        gx, gy = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)
        xx, xy, yy = gx * gx, gx * gy, gy * gy
        lo, hi = _eig(float(xx.mean()), float(xy.mean()), float(yy.mean()))
        out[f"lmin{s:g}"] = lo
        if s in (2.0, 3.0):
            out[f"ldet{s:g}"], out[f"ltrace{s:g}"] = lo * hi, lo + hi
            h = [cv2.Sobel(b, cv2.CV_32F, *d, ksize=3) for d in ((2, 0), (1, 1), (0, 2))]
            C = np.array([[float((a * c).mean()) for c in h] for a in h])
            t = np.arange(16) * np.pi / 16
            u = np.stack([np.cos(t) ** 2, 2 * np.cos(t) * np.sin(t), np.sin(t) ** 2])
            out[f"hmin{s:g}"] = float(np.einsum("it,ij,jt->t", u, C, u).min())
        if s == 2.0:
            out["lmin2_var"], out["lmin2_mean"] = lo / max(var, 1e-6), lo / max(mean, 1e-6) ** 2
            g2 = xx + yy
            out["gkurt"] = float((g2 ** 2).mean() / max(float(g2.mean()) ** 2, 1e-9))
            n = img.shape[0] // TILES
            t = [m[: n * TILES, : n * TILES].reshape(TILES, n, TILES, n).mean((1, 3)) for m in (xx, xy, yy)]
            tiles = np.maximum(_eig(*t)[0], 1e-9)
            lt = np.log(tiles)
            out["tile_geo"], out["tile_med"], out["tile_p25"], out["tile_p75"] = (float(np.exp(q)) for q in (lt.mean(), np.median(lt), np.percentile(lt, 25), np.percentile(lt, 75)))
    # Two half images from alternate rows share the scene but not the pixel noise, so their cross energy is noise free.
    m = min(f[::2].shape[0], f[1::2].shape[0])
    A, B = f[::2][:m], f[1::2][:m]
    for s in (1.0, 2.0):
        ga, gb = ([cv2.Sobel(cv2.GaussianBlur(q, (0, 0), sigmaX=s, sigmaY=s / 2), cv2.CV_32F, *d, ksize=3) for d in ((1, 0), (0, 1))] for q in (A, B))
        out[f"lcross{s:g}"] = _eig(float((ga[0] * gb[0]).mean()), float((ga[0] * gb[1] + ga[1] * gb[0]).mean()) / 4, float((ga[1] * gb[1]).mean()) / 4)[0]
    blur = {s: cv2.GaussianBlur(f, (0, 0), s) for s in (1.0, 1.6, 2.5, 4.0, 6.4)}
    ss = list(blur)
    for a, b in zip(ss, ss[1:]):
        out[f"dog{a:g}"] = float(((blur[a] - blur[b]) ** 2).mean())
    for lag in (2, 4, 8):
        q, L = blur[1.0], lag
        d = (q[:, L:] - q[:, :-L], q[L:] - q[:-L], q[L:, L:] - q[:-L, :-L], q[L:, :-L] - q[:-L, L:])
        out[f"vario{lag}"] = min(float((e ** 2).mean()) for e in d)
    # Fourier power per direction, above the noise floor at the highest frequencies.
    size = 384  # a fast transform length, just under the 388-pixel frame
    r, sec, win = _polar(size)
    z = rfft2((f[:size, :size] - mean) * win)
    P = z.real ** 2 + z.imag ** 2
    floor = float(np.median(P[(r > 165) & (r < 190)]))
    low = None
    for lo, hi in ((6, 13), (13, 29), (29, 63), (63, 110)):
        k = (r >= lo) & (r < hi)
        c = np.bincount(sec[k], P[k], 12) / np.bincount(sec[k], minlength=12)
        out[f"fmin{lo}"] = max(float(c.min()) - floor, 1e-3 * floor)
        out[f"fsum{lo}"] = max(float(c.mean()) - floor, 1e-3 * floor)
        low = out["fmin6"] if low is None else low
    out["fratio"] = out["fmin29"] / low
    k = (r >= 4) & (r < 120)
    amp = np.sqrt(np.maximum(P[k] - floor, 0))
    num, den = np.bincount(sec[k], amp * r[k], 12), np.bincount(sec[k], amp, 12)
    out["fcentroid"] = float((num / np.maximum(den, 1e-9)).min())
    # Single-image Fourier ring correlation from two diagonal quarter images.
    n = 192
    rr, _, w2 = _polar(n)
    Fa, Fb = (rfft2((q[:n, :n] - q.mean()) * w2) for q in (f[::2, ::2], f[1::2, 1::2]))
    y, x = np.meshgrid(np.fft.fftfreq(n, 1 / n), np.arange(n // 2 + 1), indexing="ij")
    cross, ring = (Fa * np.conj(Fb) * np.exp(-1j * np.pi * (y + x) / n)).real, rr.astype(int).ravel()
    pa, pb = (np.bincount(ring, (q.real ** 2 + q.imag ** 2).ravel()) for q in (Fa, Fb))
    out["frc"] = float(np.clip((np.bincount(ring, cross.ravel()) / np.sqrt(pa * pb))[3:90], 0.01, 1).sum())
    found = _keypoints([cv2.GaussianBlur(f, (0, 0), 1.0 * 1.35 ** i) for i in range(7)])
    res = np.sort(np.concatenate(found))[::-1]
    out["kp_n"], out["kp_sum"], out["kp_top"] = 1.0 + len(res), 1.0 + float(res.sum()), 0.2 + float(res[:100].sum()) / 100
    out["kp_fine"] = 1.0 + len(found[0])
    gx, gy = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    med = cv2.medianBlur(img, 5).astype(np.float32)
    mx, my = cv2.Sobel(med, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(med, cv2.CV_32F, 0, 1, ksize=3)
    out["lmin_med5"] = _eig(float((mx * mx).mean()), float((mx * my).mean()), float((my * my).mean()))[0]
    out["vollath4"] = max(float((f[:, 1:-1] * f[:, :-2]).mean() - (f[:, 2:] * f[:, :-2]).mean()), 1e-3)
    out["modlap"] = float((np.abs(cv2.filter2D(blur[1.6], -1, np.float32([[-1, 2, -1]]))) + np.abs(cv2.filter2D(blur[1.6], -1, np.float32([[-1], [2], [-1]])))).mean())
    return out, np.float32(tiles)


def build(v: str) -> str:
    os.environ["OMP_NUM_THREADS"] = "1"
    import cv2
    from baselines import bench
    from baselines.tables_open import FIT_CACHE
    from sem_fastgym.oob_synth import GridImages, GridSynth, load_fit

    cv2.setNumThreads(1)
    M = int(bench.active().area_margin)
    images = GridImages(bench.active().dataset, v)
    synth = GridSynth(images, load_fit(images, FIT_CACHE, exclude_outer=False))
    ext, data, tiles = tuple(s + 2 * M for s in images.size), {}, None
    for idx in np.ndindex(*ext):
        values, t = bank(np.ascontiguousarray(synth.frame(tuple(i - M - c for i, c in zip(idx, images.center)))[0]))
        if tiles is None:
            data, tiles = {k: np.zeros(ext) for k in values}, np.zeros(ext + t.shape, np.float32)
        for k, x in values.items():
            data[k][idx] = x
        tiles[idx] = t
    tmp = OUT / f"{v}.tmp.npz"
    np.savez_compressed(tmp, tiles=tiles, **data)
    os.replace(tmp, OUT / f"{v}.npz")
    return v


if __name__ == "__main__":
    from baselines import bench

    OUT.mkdir(parents=True, exist_ok=True)
    todo = [v for v in bench.active().grids() if not (OUT / f"{v}.npz").is_file()]
    with ProcessPoolExecutor(7) as pool:
        for i, v in enumerate(pool.map(build, todo)):
            print(i + 1, "of", len(todo), v, flush=True)
