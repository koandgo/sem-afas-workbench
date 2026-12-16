"""G00: dump every RECORDED frame of the 40 volumes into one uint8 array for the GPU experiments.

Writes night/cache/frames_u8.npy  (N, 388, 388) uint8, N = 25,346 (about 3.8 GB) and night/cache/frames_index.npz:
  vol   (N,)   int16  volume number (16 for vol_16)
  off   (N, 3) int16  lattice offset (z, x, y), optimum = (0, 0, 0)
  start (41,)  int64  frames of vol_k are start[k-1] : start[k]   (start[40] = N)
  map_vol_XX   (n_table_rows,) int32  env.table(vol) row -> frame index, -1 for synthetic margin rows
Synthetic margin frames are never written.  Skips if both files already exist.
"""
import os
import sys
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import cv2
import nlib as L
from nlib import env

JOB = "g00_dump"
H = W = 388
FR, IX = L.CACHE / "frames_u8.npy", L.CACHE / "frames_index.npz"


def main():
    if FR.exists() and IX.exists():
        z = np.load(IX)
        print(f"[{JOB}] already present: {len(z['vol'])} frames, {FR.stat().st_size / 1e9:.2f} GB. Nothing to do.", flush=True)
        return
    from sem_fastgym.oob_synth import GridImages
    tabs = {v: env.table(v) for v in env.ALL_VOLS}
    n_tot = int(sum(t.recorded.sum() for t in tabs.values()))
    print(f"[{JOB}] {n_tot} recorded frames in {len(tabs)} volumes -> {n_tot * H * W / 1e9:.2f} GB; estimate 2-6 min", flush=True)
    tmp = FR.with_name("frames_u8.tmp.npy")
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(n_tot, H, W))
    vol, off, start, maps = np.zeros(n_tot, np.int16), np.zeros((n_tot, 3), np.int16), [0], {}
    pr, k, worst = L.Prog(len(tabs), JOB), 0, 1.0
    for v, t in tabs.items():
        g = GridImages(env.DATA, v)
        rec_rows = np.flatnonzero(t.recorded)
        assert set(g._files) == set(map(tuple, t.off[rec_rows].tolist())), f"{v}: files do not match the table's recorded lattice"
        m = np.full(len(t.off), -1, np.int32)
        lv = np.zeros(len(rec_rows))
        for j, r in enumerate(rec_rows):
            o = tuple(int(c) for c in t.off[r])
            im = cv2.imdecode(np.fromfile(str(g._files[o]), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            assert im is not None and im.shape == (H, W), f"{v} {o}: unexpected image {None if im is None else im.shape}"
            out[k] = im
            vol[k], off[k], m[r] = int(v[-2:]), o, k
            f = im.astype(np.float64)
            lv[j] = np.log(f.var() / max(f.mean(), 1e-9) ** 2 + 1e-12)
            k += 1
        maps[f"map_{v}"] = m
        start.append(k)
        c = float(np.corrcoef(lv, t.F[rec_rows, L.LV])[0, 1])      # alignment check: sharpness of the file vs the table row
        worst = min(worst, c)
        pr.tick(f"{v} {len(rec_rows)} frames, check corr(file sharpness, table lv) {c:.4f}")
    assert k == n_tot
    out.flush()
    del out
    if worst < 0.98:
        print(f"[{JOB}] FAIL: frames do not line up with the feature table (lowest correlation {worst:.4f})", flush=True)
        os.remove(tmp)
        sys.exit(1)
    t0 = time.time()
    np.savez(IX, vol=vol, off=off, start=np.array(start, np.int64), **maps)
    os.replace(tmp, FR)
    print(f"[{JOB}] wrote {FR.name} ({FR.stat().st_size / 1e9:.2f} GB) and {IX.name} in {time.time() - pr.t0:.0f}s; lowest alignment correlation {worst:.4f}", flush=True)


if __name__ == "__main__":
    main()
