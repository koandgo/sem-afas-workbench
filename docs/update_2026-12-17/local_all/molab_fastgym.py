import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    mo.md(
        """
        # SEM-FASTGym: imitation baselines (and optional DeepFocus)

        Public code (GitHub `zzy-kevin/SEM-FASTGym`) and public data (Zenodo 10.5281/zenodo.25042491).

        1. Attach the GPU first if you want DeepFocus. Nothing else here uses it.
        2. Pick the stages and press **Start**. Keep this tab open while it runs.
        3. Download `fastgym_results.zip` from the file browser **before the session ends**.
           The zip is refreshed every time a stage or fold finishes.

        Pressing Start again after an interruption skips finished tables and folds.
        """
    )
    return (mo,)


@app.cell
def _():
    import json
    import os
    import shutil
    import subprocess
    import threading
    import time
    import urllib.request
    import zipfile
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    COMMIT = "95d5048c8623050ba747a8a16940952c23c87350"
    WORK = Path(os.environ.get("FASTGYM_WORK", "/tmp/fastgym"))
    REPO = WORK / f"SEM-FASTGym-{COMMIT}"
    PY = WORK / "venv" / "bin" / "python"
    LOGS = WORK / "logs"
    BASE = REPO / "outputs" / "baselines"
    ZIP = Path.cwd() / "fastgym_results.zip"
    PINS = [
        "numpy==2.5.5",
        "scipy==1.18.1",
        "opencv-python-headless==5.1.0.95",
        "matplotlib==3.11.2",
        "gymnasium==1.4.0",
        "stable-baselines3==2.9.2",
        "scikit-learn==1.10.0",
    ]
    ENV = dict(os.environ, MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    ENV.pop("PYTHONPATH", None)
    for _v in ("OMP", "MKL", "OPENBLAS", "NUMEXPR"):
        ENV[f"{_v}_NUM_THREADS"] = "1"
    CPUS = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()

    def gpu_name():
        if not shutil.which("nvidia-smi"):
            return None
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
        return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None

    return (
        BASE,
        COMMIT,
        CPUS,
        ENV,
        LOGS,
        PINS,
        PY,
        REPO,
        ThreadPoolExecutor,
        WORK,
        ZIP,
        gpu_name,
        json,
        shutil,
        subprocess,
        threading,
        time,
        urllib,
        zipfile,
    )


@app.cell
def _(CPUS, gpu_name, mo, shutil):
    do_imitation = mo.ui.checkbox(value=True, label="Imitation baselines (CPU): DAgger and DAgger + augmentation")
    do_deepfocus = mo.ui.checkbox(value=False, label="DeepFocus (needs the GPU)")
    folds_ui = mo.ui.multiselect(options=["0", "1", "2", "3", "4"], value=["0", "1", "2", "3", "4"], label="Folds")
    df_parallel = mo.ui.slider(1, 5, value=3, label="DeepFocus folds at once", show_value=True)
    start = mo.ui.run_button(label="Start")
    mo.vstack(
        [
            mo.md(
                f"**This machine:** {CPUS} CPUs, GPU: {gpu_name() or 'none attached'}, "
                f"{shutil.disk_usage('/tmp').free / 1e9:.0f} GB free in /tmp"
            ),
            do_imitation,
            do_deepfocus,
            folds_ui,
            df_parallel,
            start,
        ]
    )
    return df_parallel, do_deepfocus, do_imitation, folds_ui, start


@app.cell
def _(
    BASE,
    COMMIT,
    CPUS,
    ENV,
    LOGS,
    PINS,
    PY,
    REPO,
    ThreadPoolExecutor,
    WORK,
    ZIP,
    df_parallel,
    do_deepfocus,
    do_imitation,
    folds_ui,
    gpu_name,
    json,
    mo,
    shutil,
    start,
    subprocess,
    threading,
    time,
    urllib,
    zipfile,
):
    mo.stop(not start.value, mo.md("_Waiting for Start._"))

    STAGES = {}  # name -> [state, start time, end time]
    PROCS = []
    STOP = threading.Event()
    FOLDS = [int(f) for f in folds_ui.value]
    LOGS.mkdir(parents=True, exist_ok=True)

    def tail(name, n=6):
        p = LOGS / f"{name}.log"
        if not p.is_file():
            return ""
        with p.open("rb") as fh:
            fh.seek(0, 2)
            fh.seek(max(0, fh.tell() - 4000))
            text = fh.read().decode("utf-8", "replace").replace("\r", "\n")
        return "\n".join([x for x in text.splitlines() if x.strip()][-n:])

    def run(name, cmd, cwd=None):
        """Run one command, logging to LOGS/name.log. Raises if it fails."""
        if STOP.is_set():
            raise RuntimeError("stopped")
        STAGES[name] = ["running", time.time(), None]
        with (LOGS / f"{name}.log").open("w") as fh:
            proc = subprocess.Popen(
                [str(c) for c in cmd], cwd=cwd, env=ENV, stdout=fh, stderr=subprocess.STDOUT
            )
            PROCS.append(proc)
            code = proc.wait()
        STAGES[name] = ["done" if code == 0 else f"FAILED ({code})", STAGES[name][1], time.time()]
        if code != 0:
            raise RuntimeError(f"{name} failed:\n{tail(name, 25)}")

    def save_results():
        keep = []
        for pattern in (
            "outputs/feature_tables/**/*",
            "outputs/baselines/methods*/imitation*/**/*",
            "outputs/baselines/tables_deepfocus_open/**/*",
        ):
            keep += [p for p in REPO.glob(pattern) if p.is_file() and p.name != "checkpoint.pt"]
        if not keep:
            return
        tmp = ZIP.with_suffix(".partial")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for p in keep:
                z.write(p, p.relative_to(REPO))
            for p in LOGS.glob("*.log"):
                z.write(p, f"molab-logs/{p.name}")
        tmp.replace(ZIP)

    def setup():
        if not REPO.is_dir():
            STAGES["code"] = ["running", time.time(), None]
            archive = WORK / "code.zip"
            urllib.request.urlretrieve(
                f"https://github.com/zzy-kevin/SEM-FASTGym/archive/{COMMIT}.zip", archive
            )
            with zipfile.ZipFile(archive) as z:
                z.extractall(WORK)
            STAGES["code"] = ["done", STAGES["code"][1], time.time()]
        uv = shutil.which("uv")
        if uv is None:
            raise RuntimeError("uv was not found on this machine")
        gpu = gpu_name()
        marker = WORK / ("env-gpu.ok" if gpu else "env-cpu.ok")
        if not marker.is_file():
            run("env-create", [uv, "venv", "--clear", "--python", "3.12", WORK / "venv"])
            run("env-packages", [uv, "pip", "install", "--python", PY, *PINS])
            torch = [uv, "pip", "install", "--python", PY, "torch==2.8.0"]
            if not gpu:
                torch += ["--index-url", "https://download.pytorch.org/whl/cpu"]
            run("env-torch", torch)
            marker.touch()
        data = REPO / "data" / "sem_fastgym_v1"
        if not (WORK / "dataset.ok").is_file():
            run("dataset", [PY, "scripts/download_dataset.py"], cwd=REPO)
            found = len(list(data.glob("vol_*/dataset_labels.csv")))
            if found != 40:
                raise RuntimeError(f"expected 40 volumes, found {found}")
            (WORK / "dataset.ok").touch()

    def folds_left(method):
        return [
            f
            for f in FOLDS
            if not all(
                (BASE / m / method / f"fold{f}" / "selection.json").is_file()
                for m in ("methods", "methods_b25")
            )
        ]

    def imitation(workers):
        run("features", [PY, "scripts/build_feature_tables.py", "--workers", workers], cwd=REPO)
        run("boundary", [PY, "scripts/build_oob_tables.py", "--margin", 3, "--workers", workers], cwd=REPO)
        save_results()
        todo = folds_left("imitation_dagger")
        if todo:
            run("dagger", [PY, "-m", "baselines.imitation", "--workers", workers, "--folds", *todo], cwd=REPO)
        todo = folds_left("imitation_dagger_aug")
        if todo:
            with ThreadPoolExecutor(workers) as pool:
                list(
                    pool.map(
                        lambda f: run(
                            f"interpolation-fold{f}",
                            [PY, "scripts/precompute_interpolation_tables.py", "--folds", f],
                            cwd=REPO,
                        ),
                        todo,
                    )
                )
            run(
                "dagger-augmented",
                [PY, "-m", "baselines.imitation", "--augment", "--workers", workers, "--folds", *todo],
                cwd=REPO,
            )

    # DeepFocus training reads only grid_shape from the open-world tables, so write just the
    # geometry. These are not measurement tables and are never included in the results zip.
    GEOMETRY = """
import sys; sys.path.insert(0, ".")
import numpy as np
from baselines import bench
from sem_fastgym.oob_synth import GridImages
B = bench.active(); B.tables_dir.mkdir(parents=True, exist_ok=True)
for g in B.grids():
    p = B.tables_dir / f"{g}.npz"
    if not p.is_file():
        np.savez(p, grid_shape=np.asarray(GridImages(B.dataset, g).size), margin=B.area_margin)
"""

    def deepfocus(workers, parallel):
        if not gpu_name():
            raise RuntimeError("DeepFocus needs the GPU, and none is attached")
        run("geometry", [PY, "-c", GEOMETRY], cwd=REPO)
        run("frames", [PY, "-m", "baselines.frames_open", "--workers", workers], cwd=REPO)
        todo = [
            f for f in FOLDS
            if not (BASE / "tables_deepfocus_open/pair" / f"fold{f}" / "train_info.json").is_file()
        ]
        with ThreadPoolExecutor(parallel) as pool:
            list(
                pool.map(
                    lambda f: run(
                        f"deepfocus-fold{f}",
                        [PY, "-m", "baselines.deepfocus_style", "--arms", "pair", "--steps", 1000000, "--folds", f],
                        cwd=REPO,
                    ),
                    todo,
                )
            )

    def render(note=""):
        lines = ["| Stage | State | Minutes |", "|---|---|---|"]
        for n, (state, t0, t1) in list(STAGES.items()):
            lines.append(f"| {n} | {state} | {((t1 or time.time()) - t0) / 60:.1f} |")
        logs = "\n\n".join(
            f"**{n}**\n```\n{tail(n)}\n```"
            for n, s in list(STAGES.items())
            if s[0] != "done"
        )
        return mo.md("\n".join(lines) + "\n\n" + logs + "\n\n" + note)

    def work(which, errors):
        try:
            which()
        except Exception as e:
            errors.append(str(e))

    errors = []
    try:
        for group in ("setup", "main"):
            if group == "setup":
                jobs = [setup]
            else:
                both = do_imitation.value and do_deepfocus.value
                n = max(1, CPUS // 2) if both else CPUS
                jobs = []
                if do_imitation.value:
                    jobs.append(lambda: imitation(n))
                if do_deepfocus.value:
                    jobs.append(lambda: deepfocus(n, df_parallel.value))
            threads = [threading.Thread(target=work, args=(j, errors), daemon=True) for j in jobs]
            for t in threads:
                t.start()
            saved = 0
            while any(t.is_alive() for t in threads):
                mo.output.replace(render())
                finished = len(list(BASE.glob("methods*/imitation*/fold*/selection.json"))) + len(
                    list(BASE.glob("tables_deepfocus_open/*/fold*/train_info.json"))
                )
                if finished > saved:
                    time.sleep(2)
                    save_results()
                    saved = finished
                time.sleep(5)
            if errors:
                break
        save_results()
    finally:
        STOP.set()
        for p in PROCS:
            if p.poll() is None:
                p.terminate()

    scores = [
        {
            "method": p.parts[-3],
            "cap": 25 if "methods_b25" in p.parts else 50,
            "fold": p.parts[-2],
            "held-out success": json.loads(p.read_text())[
                "25" if "methods_b25" in p.parts else "50"
            ]["macro"]["success"],
        }
        for p in sorted(BASE.glob("methods*/imitation*/fold*/budget_curve.json"))
    ]
    note = "**Stopped with an error:**\n```\n" + "\n\n".join(errors) + "\n```" if errors else (
        "**Finished.** Download `fastgym_results.zip` from the file browser now."
    )
    mo.vstack([render(note), mo.ui.table(scores) if scores else mo.md("")])
    return


if __name__ == "__main__":
    app.run()
