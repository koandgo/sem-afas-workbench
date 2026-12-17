"""Runs the whole probe-and-jump test (every non-edge start, both brightness versions) and scores it. No trained model, nothing learned from any sample.

    python probe_jump_job.py [results folder]        resumes by itself if it is run again

Searches run on to 90% certainty, and every step is saved, so stopping at 50%, 70% or 90% is read off the same searches."""
import csv, json, math, os, subprocess, sys, time, zipfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; OUT = Path(sys.argv[1] if len(sys.argv) > 1 else HERE / "results"); OUT.mkdir(parents=True, exist_ok=True); ZIP = Path(os.environ.get("ZIP", HERE / "probe_jump_results.zip"))
BIG = os.environ.get("PARTS", "8192"); BATCH = os.environ.get("BATCH", "96"); EXTRA = sys.argv[2:]
ARMS = [("corrected_a", "corrected", []), ("raw_a", "raw", []), ("corrected_noisy", "corrected", ["snr=1.5"]), ("raw_noisy", "raw", ["snr=1.5"]), ("corrected_b", "corrected", ["seed=1"]), ("raw_b", "raw", ["seed=1"])]
NAMES = {"corrected_a": "brightness divided out", "raw_a": "brightness left in", "corrected_b": "divided out, repeat", "raw_b": "left in, repeat", "corrected_noisy": "divided out, looser noise cut-off", "raw_noisy": "left in, looser noise cut-off"}


def stop(q, t):
    """(right?, images) if this search had stopped as soon as an imaged setting reached certainty t"""
    seen, last = set(), None
    for n, e in enumerate(q["trail"], 1):
        x = tuple(e[:3])
        if e[3]: seen.add(x); last = x
        if len(e) > 4:
            top, p = tuple(e[4][:3]), e[4][3]
            if top in seen and p >= t and n + (top != last) <= 25: return all(a + b == 0 for a, b in zip(q["start"], top)), n + (top != last)
    return q["right"], q["images"]


def table(full):
    lines = [f"{'':48s}{'stop':>6s}{'right (%)':>16s}{'images':>14s}   searches"]
    for a, _, _ in ARMS:
        p = OUT / f"{a}.jsonl"
        if not p.exists(): continue
        rows = [json.loads(x) for x in open(p)]; v = np.array([q["vol"] for q in rows]); u = np.unique(v)
        if len(u) < 2: continue
        for t in ((.5, .7, .9) if full else (.5,)):
            r = np.array([stop(q, t) for q in rows], float); m = np.array([r[v == k].mean(0) for k in u]) * (100, 1); s = m.std(0, ddof=1)
            lines.append(f"{NAMES[a]:48s}{t:6.0%}{m[0:,0].mean():9.1f} ± {s[0]:4.1f}{m[:,1].mean():7.1f} ± {s[1]:3.1f}   {len(rows)} on {len(u)} samples")
    return "\n".join(lines)


def pack():
    t = ZIP.with_name("." + ZIP.name + ".part"); (OUT / "summary.txt").write_text(table(True), encoding="utf-8")
    with zipfile.ZipFile(t, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.iterdir()): z.write(p, f"probe_jump/{p.name}")
    os.replace(t, ZIP)


def main():
    todo, live, t0, saved = list(ARMS), {}, time.time(), time.time(); side = int(os.environ.get("SIDE", "2")); bad = []
    while todo or live:
        while todo and len(live) < side:
            a, sig, sets = todo.pop(0); cmd = [sys.executable, str(HERE / "probe_jump.py"), str(HERE / "starts.csv"), str(OUT / f"{a}.jsonl"), "--signal", sig, *EXTRA]
            for k in ("stop=.9", f"parts={BIG}", f"batch={BATCH}", *sets): cmd += ["--set", k]
            live[a] = subprocess.Popen(cmd, cwd=HERE, stdout=open(OUT / f"{a}.log", "a"), stderr=subprocess.STDOUT)
        for a, p in list(live.items()):
            if p.poll() is not None:
                live.pop(a); print(f"{(time.time()-t0)/60:.0f} min: {NAMES[a]} " + ("finished" if p.returncode == 0 else "FAILED, see its log"), flush=True); pack()
                if p.returncode: bad.append(a)
        if time.time() - saved > 300: pack(); saved = time.time()
        time.sleep(2)
    pack(); print(table(True)); print("FAILED: " + ", ".join(bad) if bad else "All done.", flush=True)


if __name__ == "__main__": main()
