"""Watchdog job queue.   python -u nq.py <lane>     (lane = cpu | gpu)

Runs night/jobs/<lane>_*.json one at a time in name order.  Job file: {"script": "j01_x.py", "args": [...],
"timeout_min": 30, "stall_min": 8}.  A job is killed with its whole process tree when it exceeds its hard time limit
or prints nothing for stall_min minutes; the queue then moves on.  New job files may be dropped in while it runs.
Stops when jobs/STOP_<lane> exists and nothing is pending, or after 4 h idle.  State: out/status_<lane>.json,
out/ledger.jsonl, logs in out/logs/.  REPORT.md is rebuilt after every job.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
JOBS, OUT, LOGS = HERE / "jobs", HERE / "out", HERE / "out" / "logs"
for d in (JOBS, OUT, LOGS):
    d.mkdir(parents=True, exist_ok=True)
lane = sys.argv[1]
PY = sys.executable


def now():
    return time.strftime("%H:%M:%S")


def status(**kw):
    (OUT / f"status_{lane}.json").write_text(json.dumps({"lane": lane, "time": now(), **kw}))


def kill_tree(pid):
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True)


def report():
    try:
        subprocess.run([PY, "-u", str(HERE / "nreport.py")], cwd=str(HERE), timeout=120, capture_output=True)
    except Exception as e:                                   # the report must never stop the queue
        print("report failed", e, flush=True)


def run(jf):
    name = jf.stem
    job = json.loads(jf.read_text())
    tmo, stall = 60 * job.get("timeout_min", 30), 60 * job.get("stall_min", 8)
    log = LOGS / f"{name}.log"
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["NIGHT_JOB"] = name
    env.setdefault("OMP_NUM_THREADS", "2")
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["PATH"] = str(Path(PY).parent / "Library" / "bin") + os.pathsep + env.get("PATH", "")
    t0 = time.time()
    with open(log, "w") as lf:
        p = subprocess.Popen([PY, "-u", str(HERE / job["script"]), *[str(a) for a in job.get("args", [])]], cwd=str(HERE), stdout=lf, stderr=subprocess.STDOUT, env=env)
        reason = None
        while p.poll() is None:
            time.sleep(5)
            el = time.time() - t0
            quiet = time.time() - log.stat().st_mtime
            try:
                last = log.read_text(errors="replace").strip().splitlines()[-1][-200:]
            except Exception:
                last = ""
            status(job=name, state="running", started=time.strftime("%H:%M:%S", time.localtime(t0)), elapsed_min=round(el / 60, 1),
                   limit_min=tmo / 60, last_line=last)
            if el > tmo:
                reason = f"killed: over the {tmo // 60} min limit"
            elif quiet > stall:
                reason = f"killed: no output for {stall // 60} min"
            if reason:
                kill_tree(p.pid)
                time.sleep(3)
                break
    el = time.time() - t0
    rc = p.poll()
    ok = reason is None and rc == 0
    state = "done" if ok else (reason or f"failed: exit code {rc}")
    (OUT / f"{name}.{'DONE' if ok else 'FAILED'}").write_text(state)
    with open(OUT / "ledger.jsonl", "a") as f:
        f.write(json.dumps({"job": name, "lane": lane, "state": state, "start": time.strftime("%H:%M:%S", time.localtime(t0)), "end": now(),
                            "minutes": round(el / 60, 1), "limit_min": tmo / 60}) + "\n")
    print(f"{now()} {name}: {state} ({el / 60:.1f} min)", flush=True)
    report()


idle0 = time.time()
print(f"{now()} queue {lane} started", flush=True)
while True:
    pend = [j for j in sorted(JOBS.glob(f"{lane}_*.json")) if not (OUT / f"{j.stem}.DONE").exists() and not (OUT / f"{j.stem}.FAILED").exists()]
    if pend:
        run(pend[0])
        idle0 = time.time()
        continue
    status(job=None, state="idle")
    if (JOBS / f"STOP_{lane}").exists() or time.time() - idle0 > 4 * 3600:
        break
    time.sleep(15)
status(job=None, state="stopped")
print(f"{now()} queue {lane} stopped", flush=True)
