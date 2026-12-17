# Second molab stage: the whole rest of the benchmark. Paste as ONE new cell at the bottom of the
# molab_fastgym notebook, in the same session, after the imitation run has finished. It reuses the
# code, dataset, environment and tables which that run left in /tmp/fastgym.
#   RL (5 folds x 3 seeds, then cap 25) starts at once.
#   Tables, frames and median tables are built first; then the classical baselines, MAPFoSt and
#   DeepFocus (GPU) run side by side, and the comparison plots come last.
# If fastgym_tables.zip (built on the laptop) is next to the notebook, its tables are used
# instead of rebuilding them.
# Results: fastgym_results_all.zip in the file browser. Running the cell again resumes.

def _stage2():
    if not (WORK / "dataset.ok").is_file():
        raise RuntimeError("Run the imitation stage first: the dataset is not set up in this session")
    out = REPO / "outputs"
    ENV.pop("PYTHONSAFEPATH", None); ENV["PYTHONPATH"] = str(REPO)
    import os; [os.kill(int(p.name), 9) for p in type(LOGS)("/proc").glob("[0-9]*") if b"train_agent.py" in (p / "cmdline").read_bytes()]
    dagger = lambda w: [run("dagger" + x, PY, "-m", "baselines.imitation", "--workers", w, *x.split()) for x in ("", "--augment")]
    zip_path = ZIP.with_name("fastgym_results_all.zip")
    states, procs, errors = {}, [], []

    def run(name, *cmd):
        states[name] = ["running", time.time(), None]
        with (LOGS / f"{name}.log").open("w") as fh:
            proc = subprocess.Popen(
                [str(c) for c in cmd], cwd=REPO, env=ENV, stdout=fh, stderr=subprocess.STDOUT
            )
            procs.append(proc)
            code = proc.wait()
        states[name] = ["done" if code == 0 else f"FAILED ({code})", states[name][1], time.time()]
        if code:
            raise RuntimeError(f"{name} failed, see its log")

    def tail(name, n=8):
        text = (LOGS / f"{name}.log").read_text(errors="replace").replace("\r", "\n")
        return "\n".join([x for x in text.splitlines() if x.strip()][-n:])

    def save():
        files = [
            p
            for root in ("runs/cv5_plain47_64_64_32", "baselines", "feature_tables")
            for p in (out / root).rglob("*")
            if p.is_file()
            and "frames_open" not in p.parts
            and "partial" not in p.name
            # RL checkpoints are bulky; DeepFocus ones are small and let a later session resume.
            and ("checkpoint" not in str(p.relative_to(out)).lower() or "tables_deepfocus_open" in p.parts)
        ]
        tmp = zip_path.with_suffix(".partial")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for p in files:
                z.write(p, p.relative_to(REPO))
            for p in LOGS.glob("*.log"):
                z.write(p, f"molab-logs/{p.name}")
        tmp.replace(zip_path)

    def rl(workers):
        missing = [
            f for f in range(5)
            if not (out / f"synthetic_tables/cv5_lmin_ptot/fold{f}/manifest.json").is_file()
        ]
        if missing:
            run("interpolation", PY, "scripts/precompute_interpolation_tables.py", "--folds", *missing)
        run("rl-cv", PY, "scripts/run_cv5.py", "--seeds", 0, 1, 2, "--workers", workers, "--skip-existing")
        run("rl-cap25", PY, "-m", "baselines.rl_reeval", "--budget", 25, "--workers", workers)

    classical = [
        "stop_at_start", "random_sampling", "coordinate_sweep", "hill_climb", "quadratic_line_search",
        "nelder_mead", "beacon", "gpr_exploit", "ong1997",
    ]

    def score(label, methods, workers):
        for cap in (50, 25):
            root = out / "baselines" / ("methods" if cap == 50 else "methods_b25")
            todo = [
                m for m in methods
                if not all((root / m / f"fold{f}" / "budget_curve.json").is_file() for f in range(5))
            ]
            if todo:
                run(f"{label}-{cap}", PY, "scripts/run_baselines.py", "--main-budget", cap,
                    "--workers", workers, "--no-plot", "--methods", *todo)

    def mapfost(workers):
        # mapfost does not declare requests or scikit-image.
        run("mapfost-packages", shutil.which("uv"), "pip", "install", "--python", PY,
            "mapfost==4.3.1", "scikit-image==0.26.0", "requests==2.34.2")
        run("mapfost-tables", PY, "-m", "baselines.mapfost_tables", "--workers", workers)
        score("mapfost-score", ["mapfost"], workers)

    def deepfocus_fold(fold):
        if not (out / f"baselines/tables_deepfocus_open/pair/fold{fold}/train_info.json").is_file():
            run(f"deepfocus-fold{fold}", PY, "-m", "baselines.deepfocus_style",
                "--arms", "pair", "--steps", 1000000, "--folds", fold)

    def deepfocus(workers):
        if not gpu_name():
            raise RuntimeError("DeepFocus needs the GPU, and none is attached")
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(deepfocus_fold, range(5)))
        score("deepfocus-score", ["deepfocus_pair"], workers)

    def tables_then_rest(workers):
        uploaded = ZIP.with_name("fastgym_tables.zip")
        if uploaded.is_file() and not (out / "baselines/tables_open").is_dir():
            with zipfile.ZipFile(uploaded) as z:
                z.extractall(REPO)
        # These skip every volume that already exists.
        run("tables", PY, "-m", "baselines.tables", "--workers", workers)
        run("open-tables", PY, "-m", "baselines.tables_open", "--workers", workers)
        run("frames", PY, "-m", "baselines.frames_open", "--workers", workers)
        # Rewrites the open tables in place, so nothing that reads them may start before it ends.
        run("median-tables", PY, "-m", "baselines.tables_open", "--workers", workers, "--add-median")
        part = max(1, workers // 3)
        rest = [
            threading.Thread(target=guarded, args=job, daemon=True)
            for job in (
                (lambda w: score("classical", classical, w), part),
                (mapfost, part),
                (deepfocus, part),
            )
        ]
        for t in rest:
            t.start()
        for t in rest:
            t.join()

    def plots(_):
        for cap in (50, 25):
            run(f"comparison-{cap}", PY, "scripts/plot_baselines.py", "--budget", cap)

    def guarded(fn, workers):
        try:
            fn(workers)
        except Exception as e:
            errors.append(str(e))

    def render():
        rows = ["| Stage | State | Minutes |", "|---|---|---|"] + [
            f"| {n} | {s} | {((t1 or time.time()) - t0) / 60:.1f} |"
            for n, (s, t0, t1) in list(states.items())
        ]
        trained = len(list((out / "runs/cv5_plain47_64_64_32").glob("seed*/*/eval_val_final.csv")))
        tables = len(list((out / "baselines/tables_mapfost_open").glob("*.npz")))
        logs = "\n\n".join(
            f"**{n}**\n```\n{tail(n)}\n```" for n, s in list(states.items()) if s[0] != "done"
        )
        return mo.md(
            "\n".join(rows) + f"\n\nRL runs finished: {trained}/15. MAPFoSt volumes: {tables}/40.\n\n" + logs
        )

    # One failed part does not stop the others.
    last = time.time()
    try:
        for jobs in ([(rl, max(1, CPUS // 2)), (tables_then_rest, CPUS), (dagger, 5)], [(plots, 0)]):
            threads = [threading.Thread(target=guarded, args=j, daemon=True) for j in jobs]
            for t in threads:
                t.start()
            while any(t.is_alive() for t in threads):
                mo.output.replace(render())
                if time.time() - last > 900:
                    save()
                    last = time.time()
                time.sleep(5)
        save()
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
    end = "Stopped with an error: " + "; ".join(errors) if errors else "Finished. Download fastgym_results_all.zip."
    mo.output.replace(mo.vstack([render(), mo.md(f"**{end}**")]))


_stage2()
