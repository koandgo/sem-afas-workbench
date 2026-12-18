"""Started by one line in the molab notebook: sets up torch if needed, runs probe_jump_job.py apart from the notebook, and shows progress."""
import os, subprocess, sys, time
from pathlib import Path
HOME, WORK = Path(os.environ.get("PJ_HOME", "/marimo")), Path(os.environ.get("PJ_WORK", "/tmp/probe_jump")); RES = HOME / "probe_jump_results"; RES.mkdir(exist_ok=True); LOG = RES / "job.txt"; EXTRA = os.environ.get("PJ_EXTRA", "").split()
try:
    import marimo as mo; show = lambda t: mo.output.replace(mo.md(t))
except Exception: show = print
def has(py): return subprocess.run([str(py), "-c", "import torch,numpy; assert torch.cuda.is_available(); (torch.ones(9, device='cuda') @ torch.ones(9, device='cuda')).item()"], capture_output=True).returncode == 0
py = Path(sys.executable)
if not has(py):
    py = WORK / "venv/bin/python"
    if not has(py):
        show("Installing torch, a few minutes ..."); subprocess.run(["uv", "venv", "--clear", str(WORK / "venv")], check=True); subprocess.run(["uv", "pip", "install", "--python", str(py), "torch", "numpy"], check=True)
    if not has(py): raise RuntimeError("torch cannot use a GPU here. Attach the GPU under Compute, then run this cell again.")
env = {**os.environ, "ZIP": str(HOME / "probe_jump_results.zip"), "PARTS": os.environ.get("PARTS", "8192"), "BATCH": os.environ.get("BATCH", "160"), "SIDE": "3", "OMP_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
job = subprocess.Popen([str(py), str(WORK / "probe_jump_job.py"), str(RES), *EXTRA], cwd=WORK, env=env, stdout=open(LOG, "a"), stderr=subprocess.STDOUT, start_new_session=True); t0 = time.time()
while True:
    done = job.poll() is not None; rows = []
    for p in sorted(RES.glob("*.jsonl")):
        log = p.with_suffix(".log"); last = log.read_text(errors="replace").strip().splitlines()[-1:] if log.exists() else [""]; rows.append(f"{p.stem}: {sum(1 for _ in open(p))} of 1794 | {last[0][:150] if last else ''}")
    show(f"**Probe and jump: {'finished' if done else 'running'}**, {(time.time() - t0) / 60:.0f} min\n\n```\n" + "\n".join(rows) + "\n\n" + "\n".join(LOG.read_text(errors="replace").strip().splitlines()[-24:]) + "\n```")
    if done: break
    time.sleep(10)
