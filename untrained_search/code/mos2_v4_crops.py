"""v4 on MoS2 with each of the five fixed 388-pixel windows (centre and the four corners), so no window is picked on the answer.
    .venv/Scripts/python.exe local/mos2_v4_crops.py   -> outputs/v4_fair/mos2_crops.json, .txt"""
import io, json, os, sys, zipfile
os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.argv = [sys.argv[0], "none"]; sys.path.insert(0, "local")
import numpy as np, v4_fair as V, feat
Z = np.load("outputs/mos2/scores.npz"); SRC = "data_mos2/2026-12-16_MoS2_hackathon_focusstigseries"
W = {"centre": (62, 62), "top-left": (0, 0), "top-right": (0, 124), "bottom-left": (124, 0), "bottom-right": (124, 124)}
A = [np.load(io.BytesIO(zipfile.ZipFile(f"{SRC}/{n}").read("data.npy")), allow_pickle=False).astype(np.float32) for n in Z["files"]]
off = Z["off"].astype(int); i0 = [i for i, o in enumerate(off) if tuple(o) == (0, 0, 0)][0]
c = V.controller(V.models("all40")); out, lines = {}, []
for name, (r, q) in W.items():
    F = np.array([feat.extract(a[r:r + 388, q:q + 388]) for a in A], np.float32)
    rank = int(np.where(np.argsort(-F[:, 133]) == i0)[0][0]) + 1
    rows = V.lattice(off, F)
    res = {"inner": V.run(F, rows, [tuple(o) for o in off if np.abs(o).max() <= 2], c), "all": V.run(F, rows, [tuple(o) for o in off], c)}
    out[name] = dict(rank_of_best=rank, **res)
    s = f"{name:12s} best ranked {rank:3d} of 343 by their sharpness | " + " | ".join(
        f"{k}: {100*np.mean([x['right'] for x in R]):5.1f}% in {np.mean([x['images'] for x in R]):4.1f}" for k, R in res.items())
    print(s, flush=True); lines.append(s)
m = {k: [np.mean([100*np.mean([x["right"] for x in out[n][k]]) for n in W]), np.mean([np.mean([x["images"] for x in out[n][k]]) for n in W])] for k in ("inner", "all")}
s = "mean of the five windows | " + " | ".join(f"{k}: {v[0]:5.1f}% in {v[1]:4.1f}" for k, v in m.items()); print(s); lines.append(s)
json.dump(out, open("outputs/v4_fair/mos2_crops.json", "w")); open("outputs/v4_fair/mos2_crops.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
