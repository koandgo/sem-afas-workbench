"""Run every available benchmark method on the demo samples and write an exportable summary.

    .venv\\Scripts\\python.exe local\\demo_summary.py

Uses the newest fastgym_results_all*.zip in the project folder or Downloads, plus
local/demo/molab_scores.json (chosen settings and scores read off molab) for anything
the zip does not hold yet. Writes local/demo/summary.html and local/demo/summary.csv.
"""

from __future__ import annotations

import csv
import io
import json
import re
import sys
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "local")]

import demo_inputs  # noqa: E402
import demo_viewer as demo  # noqa: E402
import run_baselines  # noqa: E402
from afas_rl_v2 import ObservationBuilder, RLPolicy, prepare_roi  # noqa: E402
from baselines import bench, episode  # noqa: E402
from baselines.methods import METHODS  # noqa: E402
from sem_fastgym import SEMSimulator  # noqa: E402

DEMO, CAP = ROOT / "local/demo", 50
WORK = DEMO / "results"

# key: (name, kind, how it works, what can be exported)
INFO = {
    "rl": ("RL agent (PPO)", "Neural network",
           "Compares sharpness with places it has been and picks the next small knob turn.", "policy.onnx"),
    "imitation_dagger": ("Imitation (DAgger)", "Neural network",
                         "Same inputs and moves as the RL agent, but trained to copy the shortest path.", "policy.pt"),
    "imitation_dagger_aug": ("Imitation + augmentation", "Neural network",
                             "The imitation model, trained with extra synthetic samples.", "policy.pt"),
    "deepfocus_pair": ("DeepFocus", "Neural network",
                       "Looks at two images at different focus and predicts the whole correction.", "checkpoint.pt"),
    "mapfost": ("MAPFoSt", "Physics model",
                "Fits a model of blur to two images to estimate the correction.", "Settings (JSON)"),
    "hill_climb": ("Hill climbing", "Search rule",
                   "Tries every neighbouring position and moves to the sharpest.", "Settings (JSON)"),
    "quadratic_line_search": ("Quadratic line search", "Search rule",
                              "Fits a curve along one knob at a time and jumps to its peak.", "Settings (JSON)"),
    "nelder_mead": ("Nelder-Mead", "Search rule",
                    "Moves and shrinks a four-point shape towards sharper images.", "Settings (JSON)"),
    "coordinate_sweep": ("Fixed-step sweep", "Search rule",
                         "Scans each knob over a fixed range and keeps the sharpest.", "Settings (JSON)"),
    "ong1997": ("FFT-sector rule (Ong 1997)", "Search rule",
                "Compares the image spectrum either side of focus to decide each turn.", "Settings (JSON)"),
    "beacon": ("BEACON", "Bayesian search",
               "Builds a statistical map of sharpness and samples where it may be best.", "Settings (JSON)"),
    "gpr_exploit": ("GP regression", "Bayesian search",
                    "Builds the same kind of map but always goes to its predicted best.", "Settings (JSON)"),
    "random_sampling": ("Random sampling", "Reference",
                        "Tries random nearby positions and keeps the sharpest.", "Settings (JSON)"),
    "stop_at_start": ("Stop at start", "Reference", "Does nothing. The score to beat.", "Nothing to export"),
}

# Agent-guided Bayesian search (baselines/agentic_bo.py), recorded by baselines/claude_agents.py.
# (grader, advisor, full history, trained roles): (key, name, how it works, what can be exported)
AGENTS = {
    (0, 0, 0, "landscape"): ("learned", "New search (learned prior)",
                             "Bayesian search that learned from other samples how sharpness falls off around best focus. "
                             "Stops when it is 80% sure.", "Settings (JSON)"),
    (0, 0, 0, "landscape+haiku"): ("learned_haiku", "New search + Haiku check",
                                   "The same search; Claude Haiku checks the evidence before it stops.", "Settings + prompts"),
    (0, 0, 0, ""): ("bo_plain", "Guided search, no agent",
                    "Bayesian search on a sharpness score alone. The version the agents have to beat.", "Settings (JSON)"),
    (1, 0, 0, ""): ("bo_grader", "Claude grader",
                    "Claude compares each new image with the best so far, and that comparison guides the search.", "Prompts"),
    (0, 1, 0, ""): ("bo_advisor", "Claude advisor",
                    "Claude looks at the latest images and guesses where best focus is.", "Prompts"),
    (1, 1, 0, ""): ("bo_both", "Claude grader + advisor", "Claude does both jobs.", "Prompts"),
    (1, 1, 0, "grader+advisor"): ("bo_trained", "Trained grader + advisor",
                                  "A small image model trained on other samples does both jobs. No Claude.", "model files"),
    (1, 1, 0, "advisor"): ("bo_mixed", "Claude grader + trained advisor",
                           "Claude compares images; the trained model guesses where best focus is.", "Prompts + model files"),
    (1, 0, 1, ""): ("bo_grader_all", "Claude grader, full history",
                    "As Claude grader, but shown every earlier image with its settings and score.", "Prompts"),
    (0, 1, 1, ""): ("bo_advisor_all", "Claude advisor, full history",
                    "As Claude advisor, but shown every earlier image with its settings and score.", "Prompts"),
    (1, 1, 1, ""): ("bo_both_all", "Claude grader + advisor, full history",
                    "Both jobs, shown every earlier image with its settings and score.", "Prompts"),
}


def agent_runs():
    """{volume: {key: recorded search}} from the saved Claude and trained-model demo searches."""
    out = {}
    for name in ("demo.json", "demo_history.json", "demo_trained.json", "demo_landscape.json"):
        path = ROOT / "outputs/claude_agents" / name
        for r in json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []:
            mode = (int(r["grade"]), int(r["advise"]), int(r.get("history", False)), r.get("trained", ""))
            out.setdefault(r["volume"], {})[AGENTS[mode][0]] = r
    return out


class Recorder(episode.Episode):
    """Episode that remembers every position imaged."""

    last = None

    def __init__(self, *args, **kwargs):
        self.trail = []
        Recorder.last = self
        super().__init__(*args, **kwargs)

    def acquire(self, pos):
        before = self.calls
        key = super().acquire(pos)
        if self.calls > before:
            self.trail.append(key)
        return key


def open_results():
    found = [*ROOT.glob("fastgym_results_all*.zip"), *(Path.home() / "Downloads").glob("fastgym_results_all*.zip")]
    if not found:
        raise SystemExit("no fastgym_results_all.zip in the project folder or Downloads")
    newest = max(found, key=lambda p: p.stat().st_mtime)
    print("results:", newest)
    z = zipfile.ZipFile(newest)
    keep = ("tables_open/", "tables_mapfost_open/", "tables_deepfocus_open/", "/methods/")
    for name in z.namelist():
        if any(k in name for k in keep) and "checkpoint" not in name and ".." not in name:
            z.extract(name, WORK)
    return z


def builder(normalizer) -> ObservationBuilder:
    meta = dict(RLPolicy().meta)
    if normalizer:
        meta["normalizer"] = normalizer
    return ObservationBuilder(meta)


def drive(sim, policy, act, normalizer, volume, start):
    """Closed loop for the models that pick one of 13 moves."""
    b, action, trail = builder(normalizer), None, []
    image = sim.reset(volume_id=volume, start=start)
    while True:
        trail.append([s + r for s, r in zip(start, sim.rel_pos)])
        obs = b.build(policy.features(prepare_roi(image, policy.image_hw)), last_action=action)
        action = act(obs)
        if action == policy.stop_action:
            return trail, sim.stop().outcome
        axis, change = policy.moves[action]
        image, done, _ = sim.step(**{"d" + axis.lower(): change})
        if done or len(trail) >= CAP:
            return trail, (sim.outcome or "truncated")


def imitation_net(path):
    import torch

    net = torch.nn.Sequential(torch.nn.Linear(47, 256), torch.nn.Tanh(), torch.nn.Linear(256, 256),
                              torch.nn.Tanh(), torch.nn.Linear(256, 13))
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))

    def act(obs):
        with torch.no_grad():
            return int(net(torch.as_tensor(obs).reshape(1, -1)).argmax(1)[0])
    return act


def classical(method, index, fold, volume, start):
    table = run_baselines.table(volume)
    half = [s // 2 for s in episode.grid_shape(table)]
    at = tuple(int(s + h) for s, h in zip(start, half))
    params = run_baselines.method_grid(method, fold["train"])[index]
    rng = np.random.default_rng(run_baselines.seed_for(method, volume, at))
    r = episode.run_episode(METHODS[method]["fn"], params, volume, table, at, CAP, rng)
    centred = lambda p: [int(a - h) for a, h in zip(p, half)]
    return [centred(p) for p in Recorder.last.trail], r.outcome, centred(r.final)


def score(z, scores, method, cap):
    """Mean held-out success in percent over all 40 samples and every start, or None."""
    d = "methods" if cap == 50 else "methods_b25"
    files = [f"outputs/baselines/{d}/{method}/fold{f}/budget_curve.json" for f in range(5)]
    if all(f in z.namelist() for f in files):
        values = [v for f in files for v in json.loads(z.read(f))[str(cap)]["per_grid_success"].values()]
        return round(100 * float(np.mean(values)), 1)
    return scores.get(method, {}).get(f"success_{cap}")


def rl_scores(z, cap):
    """Held-out success in percent for each RL seed whose five folds are all finished."""
    out = []
    for seed in range(3):
        run = "cv5_plain47_64_64_32"
        files = [f"outputs/runs/{run}/seed{seed}/{run}_fold{f}/eval_val_final.csv" if cap == 50
                 else f"outputs/baselines/rl_b25/rl_plain47_s{seed}/fold{f}/eval_val_final.csv" for f in range(5)]
        if not all(f in z.namelist() for f in files):
            continue
        hits = {}
        for f in files:
            for row in csv.DictReader(io.StringIO(z.read(f).decode())):
                hits.setdefault(row["grid_id"], []).append(row["outcome"] == "success")
        out.append(100 * float(np.mean([np.mean(v) for v in hits.values()])))
    return out


def verify(z, method, fold, volume, start, trail, outcome):
    """Compare a replay with the benchmark's own record of the same start, when there is one."""
    name = f"outputs/baselines/methods/{method}/fold{fold}/eval_val_final.csv"
    if name not in z.namelist():
        return None
    table = run_baselines.table(volume)
    want = [int(table[k][s + len(table[k]) // 2]) for k, s in zip(("z_vals", "x_vals", "y_vals"), start)]
    for row in csv.DictReader(io.StringIO(z.read(name).decode())):
        if row["grid_id"] == volume and [int(float(row[k])) for k in ("start_z", "start_x", "start_y")] == want:
            return row["outcome"] == outcome and int(row["steps"]) == len(trail)
    return None


# Shown twice: under the benchmark's original rules, and corrected (real images only, brightness removed from the score).
RULES = {"RL agent, 25": ("RL agent (PPO)", "The one to beat."),
         "ours stop80, 25": ("New search, stop at 80%", "Our search. Stops once it is 80% sure."),
         "ours stop90, 25": ("New search, stop at 90%", "Our search. Waits until it is 90% sure."),
         "AFAS no stencil, 25": ("SEM AFAS controller", "From the SEM AFAS repo. Takes six test images, jumps to the predicted best setting, then checks its neighbors."),
         "AFAS stencil, 25": ("SEM AFAS controller + final check", "The same, and compares all six neighbors together before it stops.")}


def spread(rows, by=(1, 1)) -> list:
    """[mean success, mean images, SD of success, SD of images] from one (success, images) row per sample."""
    x = np.array(rows, float)[:, :2] * by
    return [float(v) for v in (*x.mean(0), *x.std(0, ddof=1))]


def rules():
    """Rows for the original-and-corrected table; corrected scores come from corrected.json once they exist."""
    d = ROOT / "outputs/claude_agents"
    first = json.loads((d / "vs_afas.json").read_text(encoding="utf-8"))
    fixed = json.loads((d / "corrected.json").read_text(encoding="utf-8")) if (d / "corrected.json").is_file() else {}
    odd = ("vol_14", "vol_16", "vol_17")

    def sums(per):
        mean = lambda vs: spread([per[v] for v in vs])
        return {"all": mean(list(per)), "rest": mean([v for v in per if v not in odd])}

    return [{"name": name, "how": how, "first": sums(first[key]),
             "fixed": {**sums(fixed[key]["per"]), "starts": fixed[key]["starts"]} if key in fixed else None}
            for key, (name, how) in RULES.items()]


# What each correction does to our search. Uses the 640-start run when it is done, else the 160-start one (log line, name).
FIXES = [("Our search", "Original rules", "old lmin", None),
         ("Our search", "Brightness removed, simulated images still allowed", "old lmin/mean2, lmin level", None),
         ("Our search", "Recorded images only, strict", "recorded, lmin, strict", ("quick3", "recorded, strict, risk .3")),
         ("Our search", "Recorded images only, learns the limits", "recorded, lmin", ("quick2", "both, fall .2")),
         ("Our search", "Both corrections, strict", "recorded, corrected, strict", ("quick3", "mean2, lmin level, strict")),
         ("Our search", "Both corrections, learns the limits", "recorded, corrected, lmin level", None),
         ("Our search", "Both corrections, learns the limits, stops at 90%", "recorded, corrected, lmin level, stop 90", None),
         ("Our search", "Both corrections, learns the limits, no maps from the same day", "recorded, corrected, not same day", None)]


def arms() -> dict:
    """{name: 40 x 2 array of success and images} from the runs on 640 starts."""
    f = ROOT / "outputs/claude_agents/arms.jsonl"
    rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()] if f.is_file() else []
    return {r["name"]: np.array(r["table"])[:, :2] for r in rows}


def fixes() -> list:
    """Rows for the corrected-scores table: [success %, images] for all samples, 1-13 and 14-40."""
    done, out = arms(), []
    cut = lambda t: [spread(t[a:b], (100, 1)) for a, b in ((0, 40), (0, 13), (13, 40))]
    for who, what, name, early in FIXES:
        if name in done:
            out.append(dict(who=who, what=what, starts=640, s=cut(done[name])))
            continue
        log = ROOT / f"outputs/run-logs/{early[0]}.log" if early else None
        line = next((x for x in log.read_text(encoding="utf-8").splitlines() if x[:35].strip() == early[1]), None) if log and log.is_file() else None
        s = [[float(a), float(b)] for a, b in re.findall(r"(?:all|1-13|14-40) ([\d.]+)/([\d.]+)", line)] if line else None
        out.append(dict(who=who, what=what, starts=160 if s else 0, s=s))
    by = {}
    f = ROOT / "outputs/claude_agents/real_use_rl.json"
    for mode, rows in json.loads(f.read_text(encoding="utf-8")).items():
        for _, v, _, end, n, _ in rows:
            by.setdefault(mode, {}).setdefault(v, []).append((end == "ok", n))
    for mode, what in (("open", "Original rules"), ("block", "Simulated images refused (it was trained with them), brightness not removed")):
        out.append(dict(who="RL agent", what=what, starts=25346, s=cut(np.array([np.mean(by[mode][v], 0) for v in sorted(by[mode])]))))
    return out


def deep() -> list:
    """DeepFocus, a different data set: how often each untuned method ends on the expert's focused image (local/deepfocus_hybrid.py)."""
    d = json.loads((ROOT / "outputs/deepfocus_jump/hybrid_scores.json").read_text(encoding="utf-8"))["scores"]
    rows = (("Bayesian search", "Start image and two focus probes, then straight to the Bayesian search.", 0), ("Bayesian search, 6 images first", "Also takes three images at one other random setting.", 7), ("Blur formula jump, then Bayesian search", "The same 6 images, then one jump to the formula's answer.", 10))
    return [dict(who=w, how=h, light=n, s=spread([q[k:k + 2] for q in d[g]])) for w, h, k in rows for g, n in (("raw", "Left in"), ("corrected", "Divided out"))]


def night() -> list:
    """Overnight test of the blur formula jump, 17 Dec (local/combined.py, combined_info.py, scored by combined_info_score.py).
    FASTGym: per sample, recounted the earlier way. DeepFocus: per field of view; windows averaged within their field first."""
    a = json.loads((ROOT / "outputs/combined/info_scores.json").read_text(encoding="utf-8")); w = json.loads((ROOT / "outputs/combined/info_scores_win.json").read_text(encoding="utf-8"))
    train = ("defocus_series", "defocus_series_v2"); dev = {2, 6, 10, 15, 19, 22, 26, 30, 34, 38}
    def by_field(d, tag, sig, arm, keep):
        keys, rows = d[f"deepfocus{tag} keys"], np.array(d[f"deepfocus{tag} {sig}"][arm]); f = [k.split("#")[0] for k in keys]
        return [rows[[i for i, x in enumerate(f) if x == s]].mean(0) for s in sorted(set(f)) if keep(s)]
    groups = [("FASTGym, 30 test samples", lambda sig, arm: [x for k, x in zip(a["fastgym keys"], a[f"fastgym {sig}"][arm]) if int(k) not in dev]),
              ("DeepFocus, 40 training fields", lambda sig, arm: by_field(a, "", sig, arm, lambda s: s.split("/")[0] in train)),
              ("DeepFocus, 7 test fields", lambda sig, arm: by_field(a, "", sig, arm, lambda s: s.split("/")[0] not in train)),
              ("DeepFocus windows, 40 training fields", lambda sig, arm: by_field(w, "_win", sig, arm, lambda s: s.split("/")[0] in train)),
              ("DeepFocus windows, 7 test fields", lambda sig, arm: by_field(w, "_win", sig, arm, lambda s: s.split("/")[0] not in train))]
    arms = (("bayes", "Bayesian search only"), ("jump", "Bayesian, then jump to the middle of the formula's guesses"), ("jump_top", "Bayesian, then jump to the formula's most likely setting"), ("info_jump", "Information-seeking images, then jump"))
    return [dict(data=g, who=lab, s=[spread(get(sig, arm)) for sig in ("raw", "corrected")]) for g, get in groups for arm, lab in arms]


def two() -> dict:
    """Known and New settings beside the RL agent, only from starts off every edge (local/inner_scores.py)."""
    d = json.loads((ROOT / "outputs/claude_agents/inner_starts.json").read_text(encoding="utf-8"))
    rows = [("Our search, Known", "Learned from samples recorded on other days.", "known raw stop50", "Left in"),
            ("Our search, Known", "Learned from samples recorded on other days.", "known corrected stop50", "Divided out"),
            ("Our search, New", "Nothing from any other sample.", "new raw stop50", "Left in"),
            ("Our search, New", "Nothing from any other sample.", "new corrected stop50", "Divided out"),
            ("RL agent", "As published. Simulated images allowed.", "rl published", "Left in"),
            ("RL agent", "The same agent, recorded images only. It was trained with simulated ones.", "rl refused", "Left in"),
            ("RL agent, retrained", "Trained and tested on recorded images only. Its training included same-day samples.", "rl recorded raw", "Left in"),
            ("RL agent, retrained", "Trained and tested on recorded images only. Its training included same-day samples.", "rl recorded corrected", "Divided out")]
    out = []
    for who, how, key, light in rows:
        r = d["arms"][key]["inner"]
        cut = [spread([r["per"][v] for v in sorted(r["per"]) if a <= int(v[4:]) <= b]) for a, b in ((1, 40), (1, 13), (14, 40))]
        out.append(dict(who=who, how=how, light=light, s=cut, starts=r["starts"]))
    f = json.loads((ROOT / "outputs/probe_jump/finish_scores.json").read_text(encoding="utf-8")); new = []
    for end, how in (("Bayesian finish", "No trained model. Two probes, a blur formula to find the best setting, then a Bayesian search on sharpness around it."), ("Bayesian, no blur formula (control)", "Two probes, then the Bayesian search on sharpness straight away. No blur formula."), ("with finish", "Blur formula, then a check of all six neighbours."), ("no finish", "Blur formula only, nothing after it.")):
        for key, light in (("left in", "Left in"), ("divided out", "Divided out")):
            per = f[f"{key}, {end}"]; new.append(dict(who="Probe and jump", how=how, light=light, s=[spread([per[v - 1][:2] for v in range(a, b + 1)]) for a, b in ((1, 40), (1, 13), (14, 40))], starts=1794))
    out[4:4] = new
    return dict(rows=out, credited=[d["arms"][f"rl recorded {k}, credited"]["inner"]["mean"][0] for k in ("raw", "corrected")], versus=d["versus"])


def checked():
    """Search alone against search + Sonnet under the fair rules, once that run is complete (local/sonnet_score.py)."""
    f = ROOT / "outputs/claude_agents/sonnet_fair.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None


def method_sds(methods) -> None:
    """Add the spread between samples to each benchmark score that still has its per-sample results."""
    z = zipfile.ZipFile(max([*ROOT.glob("fastgym_results_all*.zip"), *(Path.home() / "Downloads").glob("fastgym_results_all*.zip")], key=lambda p: p.stat().st_mtime))
    have, sd = set(z.namelist()), lambda v: 100 * float(np.std(v, ddof=1))
    first = json.loads((ROOT / "outputs/claude_agents/vs_afas.json").read_text(encoding="utf-8"))
    for m in methods:
        for cap in (50, 25):
            values, d = None, "methods" if cap == 50 else "methods_b25"
            files = [f"outputs/baselines/{d}/{m['key']}/fold{f}/budget_curve.json" for f in range(5)]
            saved = {"rl": f"RL agent, {cap}", "learned": f"ours stop80, {cap}"}.get(m["key"])
            if saved:
                values = [r[0] for r in first[saved].values()]
            elif m["key"] == "bo_plain":
                values = [v for f in range(5) for v in json.loads((ROOT / files[f].replace("bo_plain", "guided_bo")).read_text(encoding="utf-8"))[str(cap)]["per_grid_success"].values()]
            elif all(f in have for f in files):
                values = [v for f in files for v in json.loads(z.read(f))[str(cap)]["per_grid_success"].values()]
            if values and m[f"s{cap}"] is not None:
                if abs(100 * np.mean(values) - m[f"s{cap}"]) > .11:
                    print(f"SD left out, the mean differs: {m['key']} {cap}: {100 * np.mean(values):.2f} and {m[f's{cap}']}")
                    continue
                m[f"sd{cap}"] = sd(values)


def page_only() -> None:
    """Rebuild the page from the data already in it, with fresh original-and-corrected scores."""
    old = (DEMO / "summary.html").read_text(encoding="utf-8")
    data, _ = json.JSONDecoder().raw_decode(old[old.index("const D=") + 8:].replace("<\\/", "</"))
    data["rules"], data["fixes"], data["two"], data["deep"], data["night"] = rules(), fixes(), two(), deep(), night()
    data["versus"] = json.loads((ROOT / "outputs/claude_agents/final_table.json").read_text(encoding="utf-8"))
    data["checked"] = checked()
    method_sds(data["methods"])
    (DEMO / "summary.html").write_text(PAGE.replace("__INPUTS__", demo_inputs.html()).replace("__DATA__", json.dumps(data).replace("</", "<\\/")), encoding="utf-8")
    print("rebuilt", DEMO / "summary.html")


def main() -> None:
    z = open_results()
    local = replace(bench.v1(), root=WORK / "outputs/baselines")
    bench.active = lambda: local
    episode.Episode = Recorder
    scores = json.loads((DEMO / "molab_scores.json").read_text(encoding="utf-8"))
    folds = local.plan()["folds"]
    sim, policy = SEMSimulator(ROOT / "data/sem_fastgym_v1", max_steps=CAP), RLPolicy()
    samples, rows, agents = [], [], agent_runs()
    for volume, start in demo.picks(sim):
        fold = next(f for f in folds if volume in f["val"])
        k, runs = fold["fold"], {}
        for method in INFO:
            final = None
            try:
                if method == "rl":
                    trail, outcome = drive(sim, policy, policy.act, None, volume, start)
                elif method.startswith("imitation"):
                    path = local.methods_dir(50) / method / f"fold{k}/policy.pt"
                    norm = f"outputs/runs/cv5_plain47_64_64_32/seed0/cv5_plain47_64_64_32_fold{k}/normalizer.json"
                    trail, outcome = drive(sim, policy, imitation_net(path), json.loads(z.read(norm)), volume, start)
                else:
                    saved = f"outputs/baselines/methods/{method}/fold{k}/selection.json"
                    index = (json.loads(z.read(saved))["chosen_index"] if saved in z.namelist()
                             else scores[method]["chosen"][k])
                    trail, outcome, final = classical(method, index, fold, volume, start)
            except (FileNotFoundError, KeyError) as e:
                print(f"{volume} {method}: not available yet ({type(e).__name__}: {e})")
                continue
            final = final or trail[-1]
            away = sum(map(abs, final))
            sim.reset(volume_id=volume)
            image = demo.jpeg(sim._render_at(tuple(final))) if sim._inside_open_area(tuple(final)) else None
            runs[method] = {"outcome": outcome, "images": len(trail), "away": away, "image": image,
                            "trail": [sum(map(abs, p)) for p in trail]}
            check = verify(z, method, k, volume, start, trail, outcome)
            print(f"{volume} {method}: {outcome}, {len(trail)} images, {away} away"
                  + ("" if check is None else f", matches benchmark: {check}"))
            rows.append({"sample": volume, "method": INFO[method][0], "start_steps_away": sum(map(abs, start)),
                         "outcome": outcome, "images_used": len(trail), "final_steps_away": away})
        for key, name, *_ in AGENTS.values():
            r = agents.get(volume, {}).get(key)
            if r is None:
                continue
            final = tuple(int(v) for v in r["final"])
            sim.reset(volume_id=volume)
            image = demo.jpeg(sim._render_at(final)) if sim._inside_open_area(final) else None
            runs[key] = {"outcome": r["outcome"], "images": r["images"], "away": r["steps_off"], "image": image,
                         "trail": [sum(map(abs, p)) for p in r["path"]]}
            rows.append({"sample": volume, "method": name, "start_steps_away": sum(map(abs, start)),
                         "outcome": r["outcome"], "images_used": r["images"], "final_steps_away": r["steps_off"]})
        sim.reset(volume_id=volume)
        samples.append({"volume": volume, "away": sum(map(abs, start)), "runs": runs,
                        "start": demo.jpeg(sim._render_at(tuple(start))), "best": demo.jpeg(sim._render_at((0, 0, 0)))})
    methods = []
    for key, (name, kind, how, export) in INFO.items():
        s50, s25 = score(z, scores, key, 50), score(z, scores, key, 25)
        note = scores.get(key, {}).get("note", "")
        if key == "rl":
            r50, r25 = rl_scores(z, 50), rl_scores(z, 25)
            s50, s25 = (round(float(np.mean(r)), 1) if r else None for r in (r50, r25))
            each = lambda r: ", ".join(f"{v:.1f}%" for v in r) or "not run yet"
            note = (f"the benchmark scores are the mean of separately trained agents (50 images: {each(r50)}; "
                    f"25 images: {each(r25)}), tested on samples they never saw. The runs shown on the four samples "
                    "use the project's pretrained model, which was trained on all 40 samples, so those four results "
                    "are not a fair comparison.")
        methods.append({"key": key, "name": name, "kind": kind, "how": how, "export": export,
                        "s50": s50, "s25": s25, "note": note})
    methods.sort(key=lambda m: -1 if m["s50"] is None else m["s50"], reverse=True)
    full = json.loads((ROOT / "outputs/claude_agents/full_report.json").read_text(encoding="utf-8"))
    ours = {"learned": [100 * full[f"new_80 cap{c} all"]["success"] for c in (50, 25)],
            "bo_plain": [100 * full["guided_bo"][c] for c in ("50", "25")]}
    for key, name, how, export in AGENTS.values():
        if any(key in s["runs"] for s in samples):
            s50, s25 = (round(v, 1) for v in ours[key]) if key in ours else (None, None)
            methods.append({"key": key, "name": name, "kind": "Guided search (ours)", "how": how, "export": export,
                            "s50": s50, "s25": s25, "note": "", "agent": True})
    method_sds(methods)
    table = json.loads((ROOT / "outputs/claude_agents/final_table.json").read_text(encoding="utf-8"))
    for r in rows:
        m = next(m for m in methods if m["name"] == r["method"])
        r["benchmark_success_50_percent"], r["benchmark_success_25_percent"] = m["s50"], m["s25"]
    with (DEMO / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    data = json.dumps({"rules": rules(), "fixes": fixes(), "two": two(), "deep": deep(), "night": night(), "checked": checked(), "versus": table, "full": full, "methods": methods, "samples": samples, "csv": (DEMO / "summary.csv").read_text(encoding="utf-8")})
    (DEMO / "summary.html").write_text(PAGE.replace("__INPUTS__", demo_inputs.html()).replace("__DATA__", data.replace("</", "<\\/")), encoding="utf-8")
    print("wrote", DEMO / "summary.html")


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>SEM autofocus: all methods</title>
<style>
:root{color-scheme:light dark;--bg:#fff;--fg:#1b1f23;--dim:#5c6670;--line:#d5dade;--mark:#1667b7;--good:#1a7f4b}
@media (prefers-color-scheme:dark){:root{--bg:#15181b;--fg:#e8ebed;--dim:#9aa4ad;--line:#363d43;--mark:#6db1f2;--good:#62c795}}
*{box-sizing:border-box}body{margin:0 auto;padding:20px;max-width:1080px;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif}
h1{font-size:21px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 4px}p,ul{margin:0 0 12px;color:var(--dim);max-width:75ch}ul{padding-left:20px}
.row{display:flex;gap:8px;margin:12px 0;flex-wrap:wrap}
button{font:inherit;color:inherit;background:none;border:1px solid var(--line);border-radius:6px;padding:6px 12px;cursor:pointer}
button[aria-pressed=true]{border-color:var(--mark);color:var(--mark);font-weight:600}
.wide{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:7px 14px 7px 0;border-bottom:1px solid var(--line);vertical-align:top;white-space:nowrap}
th{color:var(--dim);font-weight:500;white-space:normal}small{color:var(--dim);font-size:13px}.ok{color:var(--good);font-weight:600}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:22px 18px}
.card{break-inside:avoid}.card b{display:block}.card img,.none{width:100%;aspect-ratio:1;display:block;border-radius:4px;margin:6px 0}
.none{border:1px dashed var(--line);display:grid;place-items:center;color:var(--dim);padding:12px;text-align:center}
svg{width:100%;height:44px;display:block}.sample.off{display:none}
.view.off{display:none}.in td,.in th{white-space:normal;min-width:9ch}.in td:nth-child(1){font-weight:600}.in td:nth-child(2){min-width:26ch}
.maps{display:flex;flex-wrap:wrap;gap:24px 40px;margin:12px 0 16px}figure{margin:0;max-width:100%;overflow-x:auto}.heat{width:auto;margin-top:6px;font-size:13px}
.heat td,.heat th{width:38px;height:32px;padding:0;text-align:center;vertical-align:middle;border:2px solid var(--bg);white-space:nowrap}
@media print{.view.off{display:block}#inputs{break-before:page}.heat td{print-color-adjust:exact;-webkit-print-color-adjust:exact}:root{--bg:#fff;--fg:#1b1f23;--dim:#5c6670;--line:#d5dade;--mark:#1667b7;--good:#1a7f4b}.noprint{display:none}.sample.off{display:block}
 .sample{break-before:page}body{padding:0;max-width:none;font-size:11px}th,td{padding-right:8px}.cards{grid-template-columns:repeat(4,1fr)}}
</style>
<h1>SEM autofocus: every method compared</h1>
<div class="row noprint" id="views"><button data-v="results">Results</button><button data-v="inputs">What each model is given</button></div>
<div id="results" class="view">
<p>On the four demo samples, each method starts from the same blurry image and gets up to 50 images to find the best focus (25 for the Claude and trained-model searches). Four samples can't rank the methods; the benchmark columns can, because they cover every starting point on all 40 samples.</p>
<div class="row noprint"><button id="pdf">Save as PDF</button><button id="csv">Download CSV</button></div>
<p><b>The ± after a score is its standard deviation</b>: how much the average for each sample differs from sample to sample. A large one means a method does well on some samples and badly on others. It isn't the margin of error of the average.</p>
<h2>Fair rules: Known and New settings</h2>
<p>These are the scores to trust most. No search starts on an edge of the recorded range, which leaves 33 to 60 starts per sample. Recorded images only, no names, dates or grid sizes, and no guess about how far away the best setting is. Asking for a setting that wasn't recorded costs an image, and so does going back to the best one before stopping. The limit is 25 images, and our search stops once it is 50% sure. It used to wait for 80%. In the Known setting that took about 2 to 3 more images. It was right no more often on 120 fresh starts, and at most 1.3 points more often on the starts used here.</p>
<div class="wide"><table id="w"></table></div>
<p style="margin-top:10px" id="wn"></p>
<h2>New data: DeepFocus</h2>
<p>A separate data set with 47 fields of view and 530 starts, none of it used to design or tune the method. The search can pick from the 111 to 121 images recorded for each field, and only the expert's focused image counts as right. The limit is 25 images. Random picks find it about 20% of the time. Brightness doesn't give away the answer here. The step size was set by hand, and other sizes gave 67 to 90% with brightness left in and 54 to 72% with it divided out. RL can't be run on this data.</p>
<div class="wide"><table id="dw"></table></div>
<h3>Overnight test: does a blur formula jump help? (17 Dec)</h3>
<p>Images 4 to 6 come from Bayesian steps or are chosen by the formula to learn the most. Then the search makes one jump to the formula's guess and finishes with Bayesian steps. Choices were made only on the design samples and training fields; test results were scored once. Windows: each DeepFocus image cut into 4 or 12 separate 388-pixel windows (380 fields), averaged within each original field. <b>FASTGym:</b> no proven gain, and about a quarter of an image more. <b>DeepFocus:</b> clear gains on the training fields, which are development data. On the 7 test fields, large gains (+7.5 to +11.8) only on the windows with brightness divided out: suggestive, not proven. After calibrating the step on the training fields (half step, stop below 5%), the jump still helped there. <b>FASTGym stop rule:</b> stopping below 5% instead of 10% (picked on the design samples) added +1.3 points (+0.3 to +2.6) on the 30 test samples with brightness left in, for 0.86 more images; with it divided out, +2.2, not proven. <b>Another sharpness score</b> (hmin3) looked better on the design samples but did clearly worse on DeepFocus full-detail windows, so it isn't adopted. Full report: local/overnight_report.md.</p>
<div class="wide"><table id="nt"></table></div>
<div id="sf"></div>
<h2>Original and corrected scores</h2>
<p>The benchmark's original rules let methods profit from two things a real microscope doesn't offer, so each score is shown twice.</p>
<ul><li><b>Simulated images.</b> The benchmark adds two steps of simulated images around every real grid. Corrected scores use recorded images only, in training and in testing.</li>
<li><b>Brightness drift.</b> Samples 14 to 40 were recorded from the best setting outward while the brightness drifted, so brightness gives away part of the answer. Corrected scores remove brightness from the sharpness score.</li></ul>
<div class="wide"><table id="c"></table></div>
<p style="margin-top:10px" id="cn"></p>
<h2>Corrected scores so far</h2>
<p>How each correction changes our search, with a limit of 25 images. It stops once it is 80% sure unless the row says otherwise. These are early results: 640 starts is 16 per sample, 160 is 4 per sample.</p>
<div class="wide"><table id="f"></table></div>
<p style="margin-top:10px"><b>Strict:</b> asking for a setting outside the recorded range costs an image and only tells the search that this one setting is unavailable. <b>Learns the limits:</b> it also rules out everything past that point. The best setting is always in the middle of the grid, so knowing where the grid ends can hint at the answer. The strict rows are the safer ones to quote. A row without ± kept only its averages.</p>
<h2>New searches against the RL agent</h2>
<p><b>Original rules.</b> Every method here starts from exactly the same blurry images as the RL agent and may take up to 25. The starts come from 20 samples that were set aside while the settings and prompts were chosen. They are spread evenly from the easiest to the hardest for the RL agent.</p>
<div class="wide"><table id="r"></table></div>
<p style="margin-top:10px" id="full"></p>
<h2>Benchmark methods</h2>
<p><b>Original rules.</b> None of these has been re-scored.</p>
<div class="wide"><table id="t"></table></div>
<p style="margin-top:10px" id="notes"></p>
<h2>Our searches on the same four samples</h2>
<p>These had a limit of 25 images, half of what the methods above were given here. Two of them have been through the whole benchmark.</p>
<div class="wide"><table id="a"></table></div>
<p style="margin-top:10px">An earlier test of the trained image model, on all 40 samples with 12 starts each and 25 images: no agent 62.1% exact, trained grader 69.2%, trained advisor 69.6%, both trained 75.2%. The search settings were chosen on these same samples and the starts differ from the benchmark's, so don't compare those figures with the table above. Claude was not part of that test.</p>
<h2>What each method ended with</h2>
<p>The image where each method stopped. The line shows how far each image it took was from the best focus; lower is better.</p>
<div class="row noprint" id="tabs"></div><div id="s"></div>
</div>
<div id="inputs" class="view">__INPUTS__</div>
<script>
const pm=s=>s==null?"":` <small>\u00b1 ${s.toFixed(1)}</small>`;
const D=__DATA__,$=i=>document.getElementById(i),pct=(v,s)=>v==null?"<small>Not run yet</small>":v.toFixed(1)+"%"+pm(s);
const end=r=>r.outcome=="success"?'<span class="ok">Exact</span>':r.outcome=="left_area"?"Left the area":r.outcome=="truncated"?"Ran out of images":r.away+" off";
$("t").innerHTML="<tr><th>Method</th><th>Benchmark success, 50 images</th><th>Benchmark success, 25 images</th>"+D.samples.map(s=>`<th>Sample ${s.volume.slice(4)}</th>`).join("")+"<th>Can be exported as</th></tr>"+
 D.methods.filter(m=>!m.agent).map(m=>`<tr><td>${m.name}<br><small>${m.kind}</small></td><td>${pct(m.s50,m.sd50)}</td><td>${pct(m.s25,m.sd25)}</td>`+D.samples.map(s=>{const r=s.runs[m.key];return r?`<td>${end(r)}<br><small>${r.images} image${r.images==1?"":"s"}</small></td>`:`<td><small>${m.s50==null?"Not finished":"Needs newer zip"}</small></td>`}).join("")+`<td>${m.export}</td></tr>`).join("");
const A=D.methods.filter(m=>m.agent),P=v=>(100*v).toFixed(1)+"%",Q=v=>(v>0?"+":v<0?"\u2212":"")+Math.abs(100*v).toFixed(0);
const about={"New search, stop at 80%":"Knows from other samples how sharpness falls off; stops once it is 80% sure. No Claude.","New search, stop at 90%":"The new search, but it waits until it is 90% sure.","New search, no early stop":"The new search, always using all 24 images.",
 "GP search + RL sharpness signal":"The simpler search from before, given the sharpness signal the RL agent uses. Stops after its answer stays the same 8 times.","GP search, old signal":"The search we had before today.",
 "New search + Haiku check":"Claude Haiku checks the evidence before each stop.","New search + Sonnet check":"Claude Sonnet checks the evidence before each stop.",
 "Haiku drives":"Claude Haiku picks every setting from a table of scores. 65 of 120 searches were ended at 22 images to stay in budget.","Sonnet drives":"Claude Sonnet picks every setting from a table of scores. 48 of 60 searches were ended at 23 images to stay in budget.","Opus drives":"Claude Opus picks every setting from a table of scores. 35 of 60 searches were ended at 19 images to stay in budget.","RL agent (PPO)":"The one to beat. Average of three trained agents that never saw these samples."};
const C=v=>`${P(v[0])}${pm(100*v[2])}<br><small>${v[1].toFixed(1)} \u00b1 ${v[3].toFixed(1)} images</small>`,wait="<small>Being re-scored</small>",none="<small>Not re-scored yet</small>";
$("c").innerHTML="<tr><th>Method, 25-image limit</th><th>Original: exact</th><th>Corrected: exact</th><th>Original, without samples 14, 16, 17</th><th>Corrected, without samples 14, 16, 17</th></tr>"+D.rules.map(r=>{const w=r.name.startsWith("SEM")?none:wait;return `<tr><td>${r.name}<br><small style="white-space:normal;display:block;max-width:36ch">${r.how}</small></td><td>${C(r.first.all)}</td><td>${r.fixed?C(r.fixed.all):w}</td><td>${C(r.first.rest)}</td><td>${r.fixed?C(r.fixed.rest):w}</td></tr>`}).join("");
$("w").innerHTML="<tr><th>Method</th><th>Brightness</th><th>All 40 samples</th><th>Samples 1 to 13</th><th>Samples 14 to 40</th><th>Starts</th></tr>"+D.two.rows.map(r=>`<tr><td>${r.who}<br><small style="white-space:normal;display:block;max-width:34ch">${r.how}</small></td><td>${r.light}</td>${r.s.map(v=>`<td>${v[0].toFixed(1)}%${pm(v[2])}<br><small>${v[1].toFixed(1)} \u00b1 ${v[3].toFixed(1)} images</small></td>`).join("")}<td>${r.starts.toLocaleString()}</td></tr>`).join("");
$("nt").innerHTML="<tr><th>Data</th><th>Method</th><th>Brightness left in</th><th>Brightness divided out</th></tr>"+D.night.map((r,i)=>`<tr${i%4==0?' style="border-top:2px solid #999"':''}><td>${i%4==0?r.data:""}</td><td>${r.who}</td>${r.s.map(s=>`<td>${s[0].toFixed(1)}%${pm(s[2])}<br><small>${s[1].toFixed(1)} \u00b1 ${s[3].toFixed(1)} images</small></td>`).join("")}</tr>`).join("");
$("dw").innerHTML="<tr><th>Method</th><th>Brightness</th><th>Finds the focused image</th></tr>"+D.deep.map(r=>`<tr><td>${r.who}<br><small style="white-space:normal;display:block;max-width:34ch">${r.how}</small></td><td>${r.light}</td><td>${r.s[0].toFixed(1)}%${pm(r.s[2])}<br><small>${r.s[1].toFixed(1)} \u00b1 ${r.s[3].toFixed(1)} images</small></td></tr>`).join("");
$("wn").innerHTML="<b>Brightness:</b> samples 14 to 40 were recorded from the best setting outward while the brightness drifted, so leaving it in can give away part of the answer there. Dividing it out may remove too much, so the fair score probably lies between the two. <br><b>RL scoring:</b> as in the benchmark, RL has to stop on the best setting itself. If searches that ran out of images while on the best setting also counted, retrained RL would score "+D.two.credited[0].toFixed(1)+"% with brightness left in and "+D.two.credited[1].toFixed(1)+"% with it divided out. <br><b>Also note:</b> the Known and New searches use more images than RL in every row, and New mostly runs to the limit of 25. <br><b>Probe and jump:</b> learns nothing from any sample, but its settings were picked on samples 2, 6, 10, 15, 19, 22, 26, 30, 34 and 38, so its all-40 score is slightly flattering. On the other 30 samples the version with the Bayesian finish scores 89.1% ± 23.8 with brightness left in and 77.2% ± 38.7 with it divided out, both in about 16 images, against 71.7% ± 25.5 in 18.2 for RL as published on recorded images. The lead with brightness left in is clear (10 to 25 points); with it divided out it is not proven (−5 to +16 points). Skipping the blur formula scores about the same in 1.5 fewer images. The finishes were replayed on saved searches, and these 30 samples have now been scored three times with different versions.<br><b>Known and New:</b> Two settings inside our search were chosen in earlier work on 20 of these samples, so it isn't fully independent of them. <br><b>The biggest weakness:</b> our search prefers settings near ones it has already imaged. That was added after looking at 30 test searches, and the score depends on it. On 180 non-edge starts with brightness left in, Known scores 79.6% ± 33.3 with it, 68.6% ± 38.6 with a weaker version and 53.3% ± 42.5 without it; New scores 67.6% ± 38.4, 55.7% ± 33.4 and 14.0% ± 17.8. Without it, more than half of the images go to settings that were never recorded.";
const sg=v=>(v>0?"+":v<0?"−":"")+Math.abs(v).toFixed(1),an={"alone 0.5":["Search alone, stop at 50%","No Claude. The version in the table above."],"alone 0.8":["Search alone, stop at 80%","No Claude."],sonnet:["Search + Sonnet check","Sonnet looks at the pictures and scores before each stop. The search stops once the two together are 75% sure."]};
if(D.checked)$("sf").innerHTML=`<h2>Does a Sonnet check help?</h2><p>The Known setting under the same fair rules, from the same ${D.checked.rows[0].searches.toLocaleString()} starts with and without Claude Sonnet. None of them is on an edge. The run cost $${D.checked.usd.toFixed(2)}, including starts on an edge that no longer count.</p><div class="wide"><table><tr><th>Method</th><th>Brightness</th><th>Exact</th><th>Images used</th><th>What Sonnet changes, in points (95% range)</th><th>Samples where Sonnet is better / worse</th></tr>`+D.checked.rows.map(r=>["alone 0.5","alone 0.8","sonnet"].map(k=>{const a=r.arms[k];return `<tr><td>${an[k][0]}<br><small style="white-space:normal;display:block;max-width:36ch">${an[k][1]}</small></td><td>${r.signal=="raw"?"Left in":"Divided out"}</td><td>${a.s[0].toFixed(1)}%${pm(a.s[2])}</td><td>${a.s[1].toFixed(1)}${pm(a.s[3])}</td><td>${k=="sonnet"?"":`${sg(a.gain[0])}${pm(a.gain_sd[0])}<br><small>${sg(a.range[0][0])} to ${sg(a.range[0][1])}</small>`}</td><td>${k=="sonnet"?"":a.better+" / "+a.worse}</td></tr>`}).join("")).join("")+`</table></div><p style="margin-top:10px"><b>No.</b> Sonnet found the exact setting no more often than the search alone, and used more images. It was good at telling right answers from wrong ones, but too cautious: it gave the answers it was shown about a 53% chance on average when 90% of them were right. Stopping earlier does save images, and the search now does that without Sonnet.</p>`;
$("f").innerHTML="<tr><th>Method</th><th>Rules</th><th>All 40 samples</th><th>Samples 1 to 13</th><th>Samples 14 to 40</th><th>Starts</th></tr>"+D.fixes.map(r=>`<tr><td>${r.who}</td><td style="white-space:normal;max-width:36ch">${r.what}</td>${[0,1,2].map(i=>`<td>${r.s?`${r.s[i][0].toFixed(1)}%${pm(r.s[i][2])}<br><small>${r.s[i][1].toFixed(1)}${r.s[i].length>2?` \u00b1 ${r.s[i][3].toFixed(1)}`:""} images</small>`:"<small>Running</small>"}</td>`).join("")}<td>${r.starts?r.starts.toLocaleString():""}</td></tr>`).join("");
$("cn").innerHTML="Averages over the 40 samples. Original scores use every start (25,346). "+(D.rules.some(r=>r.fixed)?"Corrected scores use "+[...new Set(D.rules.filter(r=>r.fixed).map(r=>r.fixed.starts.toLocaleString()))].join(" or ")+" starts. ":"")+"Samples 14, 16 and 17 are also left out in the last two columns because sharpness and the expert's setting disagree there once brightness is removed, or a second peak scores almost the same. The SEM AFAS scores already leave brightness out of the sharpness score, but still use simulated images. <br><br><b>How these were run.</b> Every benchmark score here, ours included, is a replay: the sharpness of every image was measured once and saved, and the searches read those saved numbers. To check that this is fair, our search (stop at 80%) was also run live in the project's official simulator from 400 starts, 10 per sample. It found the exact setting 354 times live and 352 times in the replay, and the result matched in 396 of 400. The live runs used 0.7 more images on average (14.9 against 14.1), because the simulator charges one image for going back to the best setting before stopping. The image counts for our searches leave that out; those for the RL agent and the SEM AFAS controller include it.";
const ref=D.versus.find(r=>r.name=="New search, stop at 80%");
$("r").innerHTML="<tr><th>Method</th><th>Exact</th><th>Images used</th><th>RL agent, same starts</th><th>Difference in points (95% range)</th><th>Starts</th><th>Claude cost per search</th></tr>"+[...D.versus,{name:"RL agent (PPO)",success:ref.rl,images:ref.rl_images,sd:ref.rl_sd,images_sd:ref.rl_images_sd,n:ref.n,rl:null}].sort((a,b)=>b.success-a.success).map(r=>`<tr><td>${r.name}<br><small style="white-space:normal;display:block;max-width:36ch">${about[r.name]||""}</small></td><td class="${r.lo>0?"ok":""}">${P(r.success)}${pm(100*r.sd)}</td><td>${r.images.toFixed(1)}${pm(r.images_sd)}</td><td>${r.rl==null?"":P(r.rl)+pm(100*r.rl_sd)+"<br><small>"+r.rl_images.toFixed(1)+" \u00b1 "+r.rl_images_sd.toFixed(1)+" images</small>"}</td><td>${r.rl==null?"":`${Q(r.gain)} <small>(${Q(r.lo)} to ${Q(r.hi)})</small>`}</td><td>${r.n}</td><td>${r.cost?"$"+r.cost.toFixed(r.cost<.01?4:3):"Free"}</td></tr>`).join("");
const fu=D.full["new_80 cap25 all"],fn=D.full["new_80 cap25 never tuned on"],f5=D.full["new_80 cap50 all"];
$("full").innerHTML=`<b>All 25,346 benchmark starts, original rules:</b> the new search (stop at 80%) finds the exact setting ${P(fu.success)} of the time in ${fu.images.toFixed(1)} images; the RL agent ${P(fu.rl)} in ${fu.rl_images.toFixed(1)}. With a limit of 50 images it is ${P(f5.success)} in ${f5.images.toFixed(1)} against ${P(f5.rl)} in ${f5.rl_images.toFixed(1)}. Half of those samples were used to adjust the new search. On the other half alone it is ${P(fn.success)} against ${P(fn.rl)} with 25 images.`;
$("a").innerHTML="<tr><th>Method</th><th>Benchmark success, 50 images</th><th>Benchmark success, 25 images</th>"+D.samples.map(s=>`<th>Sample ${s.volume.slice(4)}</th>`).join("")+"<th>Exact</th><th>Can be exported as</th></tr>"+
 A.map(m=>{const r=D.samples.map(s=>s.runs[m.key]);return `<tr><td>${m.name}</td><td>${pct(m.s50,m.sd50)}</td><td>${pct(m.s25,m.sd25)}</td>`+r.map(v=>v?`<td>${end(v)}<br><small>${v.images} images</small></td>`:"<td><small>Not run</small></td>").join("")+`<td>${r.filter(v=>v&&v.outcome=="success").length} of ${r.filter(v=>v).length}</td><td>${m.export}</td></tr>`}).join("");
$("notes").innerHTML=D.methods.filter(m=>m.note).map(m=>`<b>${m.name}:</b> ${m.note}`).join("<br>");
const line=(t,m)=>{const x=i=>4+i*(192/Math.max(t.length-1,1)),y=v=>38-v*(32/m);return `<svg viewBox="0 0 200 44" preserveAspectRatio="none" role="img" aria-label="Distance from best focus per image"><line x1="0" x2="200" y1="38" y2="38" stroke="var(--line)"/><polyline fill="none" stroke="var(--mark)" stroke-width="2" vector-effect="non-scaling-stroke" points="${t.map((v,i)=>x(i)+","+y(v)).join(" ")}"/></svg>`};
D.samples.forEach((s,i)=>{const m=Math.max(1,...Object.values(s.runs).flatMap(r=>r.trail)),d=document.createElement("section");d.className="sample"+(i?" off":"");
 d.innerHTML=`<h2>Sample ${s.volume.slice(4)}</h2><div class="cards"><div class="card"><b>Start</b><small>${s.away} steps from best focus</small><img src="${s.start}" alt="Starting image"></div><div class="card"><b>Best focus</b><small>The target, hidden from every method</small><img src="${s.best}" alt="Best focus"></div>`+
 D.methods.map(q=>{const r=s.runs[q.key];return `<div class="card"><b>${q.name}</b>`+(r?`<small>${end(r)}, ${r.images} image${r.images==1?"":"s"}</small>`+(r.image?`<img src="${r.image}" alt="Final image from ${q.name}">`:`<div class="none">Left the area, so there is no image</div>`)+line(r.trail,m):`<small>No result here yet</small><div class="none">${q.s50==null?"Still running or paused":"Finished, but needs a newer results zip"}</div>`)+`<small>${q.how}</small></div>`}).join("")+"</div>";$("s").append(d);
 const b=document.createElement("button");b.textContent="Sample "+s.volume.slice(4);b.setAttribute("aria-pressed",!i);b.onclick=()=>{[...$("s").children].forEach((e,j)=>e.classList.toggle("off",j!=i));[...$("tabs").children].forEach((e,j)=>e.setAttribute("aria-pressed",j==i))};$("tabs").append(b)});
const show=v=>{document.querySelectorAll(".view").forEach(e=>e.classList.toggle("off",e.id!=v));document.querySelectorAll("#views button").forEach(b=>b.setAttribute("aria-pressed",b.dataset.v==v))};
document.querySelectorAll("#views button").forEach(b=>b.onclick=()=>{history.replaceState(null,"","#"+b.dataset.v);show(b.dataset.v)});
onhashchange=()=>show(location.hash=="#inputs"?"inputs":"results");onhashchange();
$("pdf").onclick=()=>print();
$("csv").onclick=()=>{const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([D.csv],{type:"text/csv"}));a.download="sem-autofocus-summary.csv";a.click()};
</script></html>
"""

if __name__ == "__main__":
    page_only() if "--page-only" in sys.argv else main()
