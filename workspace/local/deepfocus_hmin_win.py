"""hmin3 on the DeepFocus windows (same windows and order as outputs/deepfocus_windows/spectra.npz), then the Bayesian search with it,
compared with lmin2 on the same starts by original field of view.  See local/deepfocus_hmin.py."""
import os, sys, zipfile, json, time; os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, "local"); import numpy as np
from concurrent.futures import ProcessPoolExecutor
import deepfocus_windows as DW
from deepfocus_hmin import hmin3, play
_F = {}


def one(a):
    import cv2; cv2.setNumThreads(1); from deepfocus_lmin import lmin2; k, n = a
    if k not in _F: _F[k] = zipfile.ZipFile(DW.Z[k])
    im = cv2.imdecode(np.frombuffer(_F[k].read(n), np.uint8), 0); out = []
    for y, x in DW.corners(*im.shape):
        f = np.ascontiguousarray(im[y:y + DW.W, x:x + DW.W]); out.append((np.log(hmin3(f) + 1e-12), np.log(lmin2(f) + 1e-12), np.log(f.mean())))
    return out


if __name__ == "__main__":
    t0 = time.time(); z = dict(np.load("outputs/deepfocus_windows/spectra.npz")); J = []
    for k, zz in enumerate(DW.Z):
        for n in sorted(zipfile.ZipFile(zz).namelist()):
            if n.endswith(".png") and (DW.N.search(n) or n.endswith("_focused.png") or n.endswith("_focused_after.png")): J.append((k, n))
    with ProcessPoolExecutor(5) as p: R = np.array([w for x in p.map(one, J, chunksize=8) for w in x])
    assert len(R) == len(z["series"]); err = np.abs(R[:, 1] - z["x"][:, 0, 98]).max(), np.abs(R[:, 2] - z["x"][:, 0, 97]).max()
    print(f"{len(R)} windows in {time.time()-t0:.0f}s; same window check: lmin2 max diff {err[0]:.2e}, log mean max diff {err[1]:.2e}", flush=True); assert max(err) < 1e-3
    x = z["x"].copy(); x[:, 0, 98] = R[:, 0]; z["x"] = x; np.savez_compressed("outputs/deepfocus_windows/spectra_hmin3.npz", **z)
    os.environ["DF_SPECTRA"] = "outputs/deepfocus_windows/spectra_hmin3.npz"; import combined as C; out = {}
    for sig in ("raw", "corrected"):
        St = C.starts("deepfocus", sig, 0)
        with ProcessPoolExecutor(5) as p: res = list(p.map(play, [("deepfocus", sig, s) for s in St], chunksize=8))
        out[sig] = [dict(sample=s[0], start=list(s[1]), bayes=r) for s, r in zip(St, res)]; print(f"{sig}: {len(St)} searches done, {time.time()-t0:.0f}s", flush=True)
    json.dump(out, open("outputs/combined/deepfocus_win_hmin3.json", "w"), default=float)
    rng = np.random.default_rng(0); TRAIN = ("defocus_series", "defocus_series_v2")
    print("Bayesian search on the windows, hmin3 vs lmin2 on the same starts; windows averaged within their original field first; mean ± SD and bootstrap over fields.")
    for sig, nm in (("raw", "left in"), ("corrected", "divided out")):
        A = {(r["sample"], tuple(r["start"])): r["bayes"] for r in json.load(open(f"outputs/combined/deepfocus_win_{sig}.json"))}; B = {(r["sample"], tuple(r["start"])): r["bayes"] for r in out[sig]}; assert set(A) == set(B)
        def per(D):
            fields = sorted({k[0] for k in D}); F = {f: np.mean([[100 * D[k]["right"], D[k]["images"]] for k in D if k[0] == f], 0) for f in fields}; S = sorted({f.split("#")[0] for f in fields})
            return S, np.array([np.mean([F[f] for f in fields if f.split("#")[0] == s], 0) for s in S])
        S, a = per(A); _, b = per(B)
        for g, ix in (("training fields", np.array([s.split("/")[0] in TRAIN for s in S])), ("test fields", np.array([s.split("/")[0] not in TRAIN for s in S]))):
            d = b[ix] - a[ix]; c = np.percentile(d[rng.integers(len(d), size=(20000, len(d)))].mean(1), [2.5, 97.5], axis=0)
            print(f"  {nm:11s} {g} ({ix.sum()}): lmin2 {a[ix,0].mean():5.1f} ± {a[ix,0].std(ddof=1):4.1f}% in {a[ix,1].mean():4.1f} | hmin3 {b[ix,0].mean():5.1f} ± {b[ix,0].std(ddof=1):4.1f}% in {b[ix,1].mean():4.1f} | hmin3 minus lmin2 {d[:,0].mean():+.1f} ({c[0][0]:+.1f} to {c[1][0]:+.1f}) points, {d[:,1].mean():+.2f} images; better on {(d[:,0]>0).sum()}, worse on {(d[:,0]<0).sum()}", flush=True)
