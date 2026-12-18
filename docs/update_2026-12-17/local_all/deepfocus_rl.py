"""The benchmark's RL agent (deployable afas_rl_v2 bundle, trained on SEM-FASTGym, unedited) on DeepFocus, same 530 starts
as BO-Focus (deepfocus_jump.rows), 25 images, fair rules.

DeepFocus has no lattice: each field holds the focused image plus ~10 random stigmator settings, each with a defocus sweep.
Steps are the ones BO-Focus uses there (U: 2.5 um focus, 0.625 stigmator units). An RL move of n steps on one knob asks for
the setting n*U away; it is served the nearest recorded image if that lies within TOL steps on every knob, else it is refused
(costs one image, and that move is masked at that setting), as off-grid moves are under fair rules. Frames: the 'scaled' framing
BO-Focus uses (height shrunk to 388 px, centre 388 x 388), 8-bit as recorded. Success: the agent stops on the focused image.
    python -I local/deepfocus_rl.py   -> outputs/deepfocus_rl/{features.npy,results.json,results.txt}"""
import io, json, os, re, sys, zipfile
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "local"), str(ROOT.parent / "sem-afas-workbench/playground")]
Z = [ROOT / "resources/deepfocus_dataset_0.zip", ROOT / "resources/deepfocus_dataset_2.zip", Path(r"C:\Users\koand\Downloads\deepfocus_dataset_1.zip")]
N = re.compile(r"series_(\d+)_def(-?\d+)_astx(-?\d+)_asty(-?\d+)_(base|pert(-?\d+))\.png$")
U = np.array([2500., 625., 625.]); LIMIT = 25; OUT = ROOT / "outputs/deepfocus_rl"; _F, _P = {}, []


def jobs():
    """Same enumeration as deepfocus_spectra.py, so row i here is row i of spectra.npz."""
    J = []
    for k, z in enumerate(Z):
        for n in sorted(zipfile.ZipFile(z).namelist()):
            if not n.endswith(".png"): continue
            if N.search(n) or n.endswith("_focused.png") or n.endswith("_focused_after.png"): J.append((k, n))
    return J


def feat(a):
    import cv2; cv2.setNumThreads(1)
    if not _P:
        import rl_agent; _P.append(rl_agent.load()[1])
    k, n = a; _F[k] = _F.get(k) or zipfile.ZipFile(Z[k])
    im = cv2.imdecode(np.frombuffer(_F[k].read(n), np.uint8), 0); h, w = im.shape
    s = cv2.resize(im, (round(w * 388 / h), 388), interpolation=cv2.INTER_AREA); x = (s.shape[1] - 388) // 2
    return np.asarray(_P[0].features(np.ascontiguousarray(s[:, x:x + 388])), np.float32)


def play(start, E, agent, policy, tol):
    t, _, tri = start; u = E["fields"][t]; P = E["P"][u]; pos = int(np.flatnonzero(u == tri[0])[0])
    b = agent.ObservationBuilder(policy.meta); used, masked, AX = 1, {}, {"Z": 0, "X": 1, "Y": 2}
    obs = b.build(E["F"][u[pos]], last_action=None); trail = [pos]
    while True:
        lg = policy.session.run(None, {policy.input_name: obs.reshape(1, -1).astype(np.float32)})[0][0].astype(float)
        for a in masked.get(pos, ()): lg[a] = -np.inf
        a = int(np.argmax(lg))
        if a == policy.stop_action: return dict(right=bool(E["kind"][u[pos]] == 1), images=used, stopped=True, trail=trail)
        if used >= LIMIT: return dict(right=False, images=used, stopped=False, trail=trail)
        axis, n = policy.moves[a]; want = P[pos].copy(); want[AX[axis]] += n; used += 1
        d = np.abs(P - want).max(1); d[pos] = np.inf
        if d.min() > tol: masked.setdefault(pos, set()).add(a); continue
        pos = int(np.argmin(np.where(d <= tol, ((P - want) ** 2).sum(1), np.inf))); trail.append(pos)
        obs = b.build(E["F"][u[pos]], last_action=a)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); fp = OUT / "features.npy"
    z = np.load(ROOT / "outputs/deepfocus_jump/spectra.npz"); series, at, kind = z["series"], z["at"].astype(float), z["kind"]
    if not fp.exists():
        J = jobs(); assert len(J) == len(series), (len(J), len(series)); print(len(J), "images", flush=True); X = []
        with ProcessPoolExecutor(6) as p:
            for i, x in enumerate(p.map(feat, J, chunksize=16)):
                X.append(x)
                if i % 1000 == 999: print(i + 1, flush=True)
        np.save(fp, np.array(X))
    import rl_agent, deepfocus_jump as DJ
    agent, policy = rl_agent.load()
    E = dict(F=np.load(fp), kind=kind, P=(at[:, :3] + np.c_[at[:, 3], np.zeros((len(at), 2))]) / U,
             fields={t: np.flatnonzero((series == t) & (kind < 2)) for t in set(series)})
    S = DJ.rows(); lines = []; say = lambda s: (print(s, flush=True), lines.append(s)); res = {}
    fmt = lambda m: f"{m[:, 0].mean():5.1f} ± {m[:, 0].std(ddof=1):4.1f}% in {m[:, 1].mean():4.1f} ± {m[:, 1].std(ddof=1):3.1f} images"
    say(f"RL agent on DeepFocus, {len(S)} starts in {len({s[0] for s in S})} fields, 25 images, refused moves cost one image")
    for tol in (0.5, 1.0):
        R = [play(s, E, agent, policy, tol) for s in S]; res[str(tol)] = [dict(field=s[0], **r) for s, r in zip(S, R)]
        by = {}
        for s, r in zip(S, R): by.setdefault(s[0], []).append((r["right"], r["images"]))
        keys = list(by); m = np.array([[100 * np.mean([a for a, _ in by[k]]), np.mean([b for _, b in by[k]])] for k in keys])
        test = np.array([("neural_tissue" in k or "tin_on_carbon" in k) for k in keys])
        moved = np.mean([len(r["trail"]) > 1 for r in R]); stop = np.mean([r["stopped"] for r in R])
        say(f"match within {tol} step: all {len(keys)} fields {fmt(m)} | 40 training {fmt(m[~test])} | 7 test {fmt(m[test])}")
        say(f"   pooled {100*np.mean([r['right'] for r in R]):.1f}%; stopped {100*stop:.0f}% of runs; moved at least once {100*moved:.0f}%")
    json.dump(res, open(OUT / "results.json", "w")); open(OUT / "results.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
