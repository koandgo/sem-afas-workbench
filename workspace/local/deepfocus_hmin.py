"""Fresh-data check of the FASTGym candidate score hmin3 (picked on the FASTGym design samples only) on DeepFocus.
Computes log hmin3 on the same 'scaled' 388 px frame as outputs/deepfocus_jump/spectra.npz (same image order), and writes a copy of that file
with column 98 (log lmin2) replaced by log hmin3 -> outputs/deepfocus_jump/spectra_hmin3.npz.  Column 97 (log mean) is unchanged, so
'corrected' = log hmin3 - 2 log mean, its own scaling law.  Then the Bayesian search (combined.py, planned settings) runs on all 47 fields."""
import os, sys, zipfile, json, time; os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, "local"); import numpy as np
from concurrent.futures import ProcessPoolExecutor
import deepfocus_spectra as DS
_F = {}


def hmin3(f):
    import cv2; b = cv2.GaussianBlur(f.astype(np.float32), (0, 0), 3.0)
    h = [cv2.Sobel(b, cv2.CV_32F, *d, ksize=3) for d in ((2, 0), (1, 1), (0, 2))]; C = np.array([[float((a * c).mean()) for c in h] for a in h])
    t = np.arange(16) * np.pi / 16; u = np.stack([np.cos(t) ** 2, 2 * np.cos(t) * np.sin(t), np.sin(t) ** 2]); return float(np.einsum("it,ij,jt->t", u, C, u).min())


def one(a):
    import cv2; cv2.setNumThreads(1); k, n = a
    if k not in _F: _F[k] = zipfile.ZipFile(DS.Z[k])
    im = cv2.imdecode(np.frombuffer(_F[k].read(n), np.uint8), 0); h, w = im.shape; s = cv2.resize(im, (round(w * 388 / h), 388), interpolation=cv2.INTER_AREA); x = (s.shape[1] - 388) // 2
    f = np.ascontiguousarray(s[:, x:x + 388]); return np.log(hmin3(f) + 1e-12), DS.lmin(f), np.log(f.mean())


def jobs():
    J, S = [], []
    for k, z in enumerate(DS.Z):
        for n in sorted(zipfile.ZipFile(z).namelist()):
            if not n.endswith(".png"): continue
            m = DS.N.search(n)
            if m or n.endswith("_focused.png") or n.endswith("_focused_after.png"): J.append((k, n)); S.append("/".join(n.split("/")[-3:-1]))
    return J, S


def play(a):
    import combined as C; kind, sig, start = a; return C.Play(kind, sig, start).finish()


if __name__ == "__main__":
    t0 = time.time(); z = dict(np.load("outputs/deepfocus_jump/spectra.npz")); J, S = jobs(); assert len(J) == len(z["series"]) and list(S) == list(z["series"]), "image order differs"
    with ProcessPoolExecutor(5) as p: R = np.array(list(p.map(one, J, chunksize=16)))
    err = np.abs(R[:, 1] - z["x"][:, 0, 98]).max(), np.abs(R[:, 2] - z["x"][:, 0, 97]).max(); print(f"{len(J)} images in {time.time()-t0:.0f}s; same frame check: lmin2 max diff {err[0]:.2e}, log mean max diff {err[1]:.2e}", flush=True)
    assert max(err) < 1e-3, "frames differ from spectra.npz"
    x = z["x"].copy(); x[:, 0, 98] = R[:, 0]; z["x"] = x; np.savez_compressed("outputs/deepfocus_jump/spectra_hmin3.npz", **z)
    foc = z["kind"] == 1; ser = z["series"]; Sx = sorted(set(ser)); top = {}
    for sig in ("raw", "corrected"):
        y = R[:, 0] - (2 * R[:, 2] if sig == "corrected" else 0); y0 = z["x"][:, 0, 98] - (2 * z["x"][:, 0, 97] if sig == "corrected" else 0); u = z["kind"] < 2
        top[sig] = [sum(y[(ser == s) & foc][0] >= y[(ser == s) & u].max() - 1e-12 for s in Sx), sum(y0[(ser == s) & foc][0] >= y0[(ser == s) & u].max() - 1e-12 for s in Sx)]
        print(f"{sig}: focused image is the sharpest in {top[sig][0]}/47 fields with hmin3, {top[sig][1]}/47 with lmin2", flush=True)
    os.environ["DF_SPECTRA"] = "outputs/deepfocus_jump/spectra_hmin3.npz"; import combined as C; out = {}
    for sig in ("raw", "corrected"):
        St = C.starts("deepfocus", sig, 0)
        with ProcessPoolExecutor(5) as p: res = list(p.map(play, [("deepfocus", sig, x) for x in St], chunksize=8))
        out[sig] = [dict(sample=x[0], start=list(x[1]), bayes=r) for x, r in zip(St, res)]   # same keys as combined.py rows
        print(f"{sig}: {len(St)} searches done, {time.time()-t0:.0f}s", flush=True)
    json.dump(out, open("outputs/combined/deepfocus_hmin3.json", "w"), default=float)
