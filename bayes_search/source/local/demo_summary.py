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
import sys
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "local")]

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


def rules():
    """Rows for the original-and-corrected table; corrected scores come from corrected.json once they exist."""
    d = ROOT / "outputs/claude_agents"
    first = json.loads((d / "vs_afas.json").read_text(encoding="utf-8"))
    fixed = json.loads((d / "corrected.json").read_text(encoding="utf-8")) if (d / "corrected.json").is_file() else {}
    odd = ("vol_14", "vol_16", "vol_17")

    def sums(per):
        mean = lambda vs: [float(x) for x in np.mean([per[v] for v in vs], 0)]
        return {"all": mean(list(per)), "rest": mean([v for v in per if v not in odd])}

    return [{"name": name, "how": how, "first": sums(first[key]),
             "fixed": {**sums(fixed[key]["per"]), "starts": fixed[key]["starts"]} if key in fixed else None}
            for key, (name, how) in RULES.items()]


def page_only() -> None:
    """Rebuild the page from the data already in it, with fresh original-and-corrected scores."""
    old = (DEMO / "summary.html").read_text(encoding="utf-8")
    data, _ = json.JSONDecoder().raw_decode(old[old.index("const D=") + 8:].replace("<\\/", "</"))
    data["rules"] = rules()
    (DEMO / "summary.html").write_text(PAGE.replace("__DATA__", json.dumps(data).replace("</", "<\\/")), encoding="utf-8")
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
    table = json.loads((ROOT / "outputs/claude_agents/final_table.json").read_text(encoding="utf-8"))
    for r in rows:
        m = next(m for m in methods if m["name"] == r["method"])
        r["benchmark_success_50_percent"], r["benchmark_success_25_percent"] = m["s50"], m["s25"]
    with (DEMO / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    data = json.dumps({"rules": rules(), "versus": table, "full": full, "methods": methods, "samples": samples, "csv": (DEMO / "summary.csv").read_text(encoding="utf-8")})
    (DEMO / "summary.html").write_text(PAGE.replace("__DATA__", data.replace("</", "<\\/")), encoding="utf-8")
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
@media print{:root{--bg:#fff;--fg:#1b1f23;--dim:#5c6670;--line:#d5dade;--mark:#1667b7;--good:#1a7f4b}.noprint{display:none}.sample.off{display:block}
 .sample{break-before:page}body{padding:0;max-width:none;font-size:11px}th,td{padding-right:8px}.cards{grid-template-columns:repeat(4,1fr)}}
</style>
<h1>SEM autofocus: every method compared</h1>
<p>On the four demo samples, each method starts from the same blurry image and gets up to 50 images to find the best focus (25 for the Claude and trained-model searches). Four samples can't rank the methods; the benchmark columns can, because they cover every starting point on all 40 samples.</p>
<div class="row noprint"><button id="pdf">Save as PDF</button><button id="csv">Download CSV</button></div>
<h2>Original and corrected scores</h2>
<p>The benchmark's original rules let methods profit from two things a real microscope doesn't offer, so each score is shown twice.</p>
<ul><li><b>Simulated images.</b> The benchmark adds two steps of simulated images around every real grid. Corrected scores use recorded images only, in training and in testing.</li>
<li><b>Brightness drift.</b> Samples 14 to 40 were recorded from the best setting outward while the brightness drifted, so brightness gives away part of the answer. Corrected scores remove brightness from the sharpness score.</li></ul>
<div class="wide"><table id="c"></table></div>
<p style="margin-top:10px" id="cn"></p>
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
<script>
const D=__DATA__,$=i=>document.getElementById(i),pct=v=>v==null?"<small>Not run yet</small>":v.toFixed(1)+"%";
const end=r=>r.outcome=="success"?'<span class="ok">Exact</span>':r.outcome=="left_area"?"Left the area":r.outcome=="truncated"?"Ran out of images":r.away+" off";
$("t").innerHTML="<tr><th>Method</th><th>Benchmark success, 50 images</th><th>Benchmark success, 25 images</th>"+D.samples.map(s=>`<th>Sample ${s.volume.slice(4)}</th>`).join("")+"<th>Can be exported as</th></tr>"+
 D.methods.filter(m=>!m.agent).map(m=>`<tr><td>${m.name}<br><small>${m.kind}</small></td><td>${pct(m.s50)}</td><td>${pct(m.s25)}</td>`+D.samples.map(s=>{const r=s.runs[m.key];return r?`<td>${end(r)}<br><small>${r.images} image${r.images==1?"":"s"}</small></td>`:`<td><small>${m.s50==null?"Not finished":"Needs newer zip"}</small></td>`}).join("")+`<td>${m.export}</td></tr>`).join("");
const A=D.methods.filter(m=>m.agent),P=v=>(100*v).toFixed(1)+"%",Q=v=>(v>0?"+":v<0?"\u2212":"")+Math.abs(100*v).toFixed(0);
const about={"New search, stop at 80%":"Knows from other samples how sharpness falls off; stops once it is 80% sure. No Claude.","New search, stop at 90%":"The new search, but it waits until it is 90% sure.","New search, no early stop":"The new search, always using all 24 images.",
 "GP search + RL sharpness signal":"The simpler search from before, given the sharpness signal the RL agent uses. Stops after its answer stays the same 8 times.","GP search, old signal":"The search we had before today.",
 "New search + Haiku check":"Claude Haiku checks the evidence before each stop.","New search + Sonnet check":"Claude Sonnet checks the evidence before each stop.",
 "Haiku drives":"Claude Haiku picks every setting from a table of scores. 65 of 120 searches were ended at 22 images to stay in budget.","Sonnet drives":"Claude Sonnet picks every setting from a table of scores. 48 of 60 searches were ended at 23 images to stay in budget.","Opus drives":"Claude Opus picks every setting from a table of scores. 35 of 60 searches were ended at 19 images to stay in budget.","RL agent (PPO)":"The one to beat. Average of three trained agents that never saw these samples."};
const C=v=>`${P(v[0])}<br><small>${v[1].toFixed(1)} images</small>`,wait="<small>Being re-scored</small>",none="<small>Not re-scored yet</small>";
$("c").innerHTML="<tr><th>Method, 25-image limit</th><th>Original: exact</th><th>Corrected: exact</th><th>Original, without samples 14, 16, 17</th><th>Corrected, without samples 14, 16, 17</th></tr>"+D.rules.map(r=>{const w=r.name.startsWith("SEM")?none:wait;return `<tr><td>${r.name}<br><small style="white-space:normal;display:block;max-width:36ch">${r.how}</small></td><td>${C(r.first.all)}</td><td>${r.fixed?C(r.fixed.all):w}</td><td>${C(r.first.rest)}</td><td>${r.fixed?C(r.fixed.rest):w}</td></tr>`}).join("");
$("cn").innerHTML="Averages over the 40 samples. Original scores use every start (25,346). "+(D.rules.some(r=>r.fixed)?"Corrected scores use "+[...new Set(D.rules.filter(r=>r.fixed).map(r=>r.fixed.starts.toLocaleString()))].join(" or ")+" starts. ":"")+"Samples 14, 16 and 17 are also left out in the last two columns because sharpness and the expert's setting disagree there once brightness is removed, or a second peak scores almost the same. The SEM AFAS scores already leave brightness out of the sharpness score, but still use simulated images. They are replays from saved tables, not runs in the official simulator.";
const ref=D.versus.find(r=>r.name=="New search, stop at 80%");
$("r").innerHTML="<tr><th>Method</th><th>Exact</th><th>Images used</th><th>RL agent, same starts</th><th>Difference in points (95% range)</th><th>Starts</th><th>Claude cost per search</th></tr>"+[...D.versus,{name:"RL agent (PPO)",success:ref.rl,images:ref.rl_images,n:ref.n,rl:null}].sort((a,b)=>b.success-a.success).map(r=>`<tr><td>${r.name}<br><small style="white-space:normal;display:block;max-width:36ch">${about[r.name]||""}</small></td><td class="${r.lo>0?"ok":""}">${P(r.success)}</td><td>${r.images.toFixed(1)}</td><td>${r.rl==null?"":P(r.rl)+" in "+r.rl_images.toFixed(1)}</td><td>${r.rl==null?"":`${Q(r.gain)} <small>(${Q(r.lo)} to ${Q(r.hi)})</small>`}</td><td>${r.n}</td><td>${r.cost?"$"+r.cost.toFixed(r.cost<.01?4:3):"Free"}</td></tr>`).join("");
const fu=D.full["new_80 cap25 all"],fn=D.full["new_80 cap25 never tuned on"],f5=D.full["new_80 cap50 all"];
$("full").innerHTML=`<b>All 25,346 benchmark starts, original rules:</b> the new search (stop at 80%) finds the exact setting ${P(fu.success)} of the time in ${fu.images.toFixed(1)} images; the RL agent ${P(fu.rl)} in ${fu.rl_images.toFixed(1)}. With a limit of 50 images it is ${P(f5.success)} in ${f5.images.toFixed(1)} against ${P(f5.rl)} in ${f5.rl_images.toFixed(1)}. Half of those samples were used to adjust the new search. On the other half alone it is ${P(fn.success)} against ${P(fn.rl)} with 25 images.`;
$("a").innerHTML="<tr><th>Method</th><th>Benchmark success, 50 images</th><th>Benchmark success, 25 images</th>"+D.samples.map(s=>`<th>Sample ${s.volume.slice(4)}</th>`).join("")+"<th>Exact</th><th>Can be exported as</th></tr>"+
 A.map(m=>{const r=D.samples.map(s=>s.runs[m.key]);return `<tr><td>${m.name}</td><td>${pct(m.s50)}</td><td>${pct(m.s25)}</td>`+r.map(v=>v?`<td>${end(v)}<br><small>${v.images} images</small></td>`:"<td><small>Not run</small></td>").join("")+`<td>${r.filter(v=>v&&v.outcome=="success").length} of ${r.filter(v=>v).length}</td><td>${m.export}</td></tr>`}).join("");
$("notes").innerHTML=D.methods.filter(m=>m.note).map(m=>`<b>${m.name}:</b> ${m.note}`).join("<br>");
const line=(t,m)=>{const x=i=>4+i*(192/Math.max(t.length-1,1)),y=v=>38-v*(32/m);return `<svg viewBox="0 0 200 44" preserveAspectRatio="none" role="img" aria-label="Distance from best focus per image"><line x1="0" x2="200" y1="38" y2="38" stroke="var(--line)"/><polyline fill="none" stroke="var(--mark)" stroke-width="2" vector-effect="non-scaling-stroke" points="${t.map((v,i)=>x(i)+","+y(v)).join(" ")}"/></svg>`};
D.samples.forEach((s,i)=>{const m=Math.max(1,...Object.values(s.runs).flatMap(r=>r.trail)),d=document.createElement("section");d.className="sample"+(i?" off":"");
 d.innerHTML=`<h2>Sample ${s.volume.slice(4)}</h2><div class="cards"><div class="card"><b>Start</b><small>${s.away} steps from best focus</small><img src="${s.start}" alt="Starting image"></div><div class="card"><b>Best focus</b><small>The target, hidden from every method</small><img src="${s.best}" alt="Best focus"></div>`+
 D.methods.map(q=>{const r=s.runs[q.key];return `<div class="card"><b>${q.name}</b>`+(r?`<small>${end(r)}, ${r.images} image${r.images==1?"":"s"}</small>`+(r.image?`<img src="${r.image}" alt="Final image from ${q.name}">`:`<div class="none">Left the area, so there is no image</div>`)+line(r.trail,m):`<small>No result here yet</small><div class="none">${q.s50==null?"Still running or paused":"Finished, but needs a newer results zip"}</div>`)+`<small>${q.how}</small></div>`}).join("")+"</div>";$("s").append(d);
 const b=document.createElement("button");b.textContent="Sample "+s.volume.slice(4);b.setAttribute("aria-pressed",!i);b.onclick=()=>{[...$("s").children].forEach((e,j)=>e.classList.toggle("off",j!=i));[...$("tabs").children].forEach((e,j)=>e.setAttribute("aria-pressed",j==i))};$("tabs").append(b)});
$("pdf").onclick=()=>print();
$("csv").onclick=()=>{const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([D.csv],{type:"text/csv"}));a.download="sem-autofocus-summary.csv";a.click()};
</script></html>
"""

if __name__ == "__main__":
    page_only() if "--page-only" in sys.argv else main()
