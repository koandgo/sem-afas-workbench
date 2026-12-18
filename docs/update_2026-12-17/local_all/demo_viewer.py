"""Run the pretrained autofocus agent on a few volumes and write a small HTML viewer.

    .venv\\Scripts\\python.exe local\\demo_viewer.py
"""

from __future__ import annotations

import base64
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from afas_rl_v2 import ObservationBuilder, RLPolicy, prepare_roi  # noqa: E402
from sem_fastgym import SEMSimulator  # noqa: E402

SEED, EPISODES, MIN_DISTANCE = 0, 4, 4
OUT = ROOT / "local" / "demo" / "index.html"
CLAUDE = ROOT / "outputs" / "claude_agents"
KNOB = {"Z": "Focus", "X": "Stigmator X", "Y": "Stigmator Y"}


def jpeg(image) -> str:
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("could not encode an image")
    return "data:image/jpeg;base64," + base64.b64encode(data).decode()


def episode(sim, policy, volume, start) -> dict:
    image = sim.reset(volume_id=volume, start=start)
    builder, action, frames = ObservationBuilder(policy.meta), None, []
    t0 = time.perf_counter()
    while True:
        obs = builder.build(policy.features(prepare_roi(image, policy.image_hw)), last_action=action)
        action = policy.act(obs)
        offset = [s + r for s, r in zip(start, sim.rel_pos)]
        frames.append({"image": jpeg(image), "offset": offset})
        if action == policy.stop_action:
            frames[-1]["move"] = "Stop"
            result = sim.stop()
            break
        axis, change = policy.moves[action]
        frames[-1]["move"] = f"{KNOB[axis]} {change:+d}"
        image, done, _ = sim.step(**{"d" + axis.lower(): change})
        if done:
            result = sim.result
            break
    seconds = time.perf_counter() - t0
    best = sim._get_grid_images(volume).image((0, 0, 0))
    print(f"{volume}: start {start}, {result.outcome}, {len(frames)} images, "
          f"{result.initial_distance} -> {result.final_distance} steps away, {seconds:.1f}s")
    return {"volume": volume, "outcome": result.outcome, "final": result.final_distance,
            "best": jpeg(best), "frames": frames}


def picks(sim) -> list:
    """The demo's samples and blurry starting points, fixed by SEED."""
    rng, chosen = np.random.default_rng(SEED), []
    for volume in sorted(rng.choice(sim.volume_ids, EPISODES, replace=False).tolist()):
        # Starts close to the optimum would show nothing, so draw from those farther away.
        far = [o for o in sim.start_offsets(volume) if sum(map(abs, o)) >= MIN_DISTANCE]
        chosen.append((volume, tuple(int(v) for v in far[int(rng.integers(len(far)))])))
    return chosen


def knob_change(a, b) -> str:
    parts = [f"{name} {int(v - u):+d}" for name, u, v in zip(KNOB.values(), a, b) if u != v]
    return ", ".join(parts) or "no change"


def searches(sim) -> list:
    """Searches saved by ``python -m baselines.claude_agents demo``, in the viewer's format."""
    saved = [p for p in (CLAUDE / n for n in ("demo.json", "demo_history.json", "demo_trained.json", "demo_landscape.json")) if p.is_file()]
    out = []
    for r in (r for p in saved for r in json.loads(p.read_text(encoding="utf-8"))):
        if sim._volume_id != r["volume"]:
            sim.reset(volume_id=r["volume"])
        path = [tuple(int(v) for v in q) for q in r["path"]]
        final = tuple(int(v) for v in r["final"])
        grades = {tuple(g["new"]): g for g in r["grades"]}
        advice = {g["after"]: g for g in r["advice"]}
        frames, seen = [], []
        for n, q in enumerate(path, 1):
            f = {"image": jpeg(sim._render_at(q)), "offset": q, "said": []}
            g = grades.get(q)
            if g:
                old, sure = path.index(tuple(int(v) for v in g["old"])) + 1, g["p_new"]
                f["said"].append(f"Grader: this image is {'sharper' if sure >= .5 else 'blurrier'} than image {old} "
                                 f"({100 * max(sure, 1 - sure):.0f}% sure).")
            if n in advice:
                d = np.array(advice[n]["guess"]) - path[0]
                f["said"].append("Advisor: the sharpest setting is probably near "
                                 + ", ".join(f"{k} {v:+.1f}" for k, v in zip(KNOB.values(), d)) + " from the start.")
            f["said"] += r.get("said", {}).get(str(n), [])
            f["move"] = knob_change(q, path[n]) if n < len(path) else "Stop"
            frames.append(f)
        frames.append({"image": jpeg(sim._render_at(final)), "offset": final, "said": [], "move": "Answer",
                       "shown": path.index(final) + 1 if final in path else 0})
        key = {(0, 0): "plain", (1, 0): "grader", (0, 1): "advisor", (1, 1): "both"}[int(r["grade"]), int(r["advise"])]
        key += "_all" if r.get("history") else ""
        key = {"": key, "advisor": "mixed", "grader+advisor": "trained", "landscape": "learned",
               "landscape+haiku": "learned_haiku"}[r.get("trained", "")]
        out.append({"volume": r["volume"], "method": key, "final": r["steps_off"], "frames": frames})
    return out


def main() -> None:
    sim, policy = SEMSimulator(ROOT / "data/sem_fastgym_v1"), RLPolicy()
    runs, best = [], {}
    for volume, start in picks(sim):
        r = episode(sim, policy, volume, start)
        best[volume] = r.pop("best")
        runs.append({**r, "method": "rl"})
    runs += searches(sim)
    m = policy.meta
    model = (f"<code>{m['model_id']}</code>, the project's pretrained PPO reinforcement learning agent. "
             f"A small neural network that reads {m['n_features']} sharpness measurements per image and turns one knob "
             f"at a time. It was trained on all 40 samples, including these, so its results here are flattering.")
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(PAGE.replace("__MODEL__", json.dumps(model)).replace("__BEST__", json.dumps(best))
                   .replace("__RUNS__", json.dumps(runs)), encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>SEM autofocus demo</title>
<style>
:root{color-scheme:light dark;--bg:#fff;--fg:#1b1f23;--dim:#5c6670;--line:#d5dade;--mark:#1667b7}
@media (prefers-color-scheme:dark){:root{--bg:#15181b;--fg:#e8ebed;--dim:#9aa4ad;--line:#363d43;--mark:#6db1f2}}
body{margin:0 auto;padding:20px;max-width:1080px;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif}
h1{font-size:20px;margin:0 0 8px}h2{font-size:15px;margin:24px 0 6px}p{margin:0 0 14px;color:var(--dim)}
.row{display:flex;gap:8px;align-items:center;margin:10px 0;flex-wrap:wrap}.row>span{min-width:64px;color:var(--dim)}
button{font:inherit;color:inherit;background:none;border:1px solid var(--line);border-radius:6px;padding:6px 12px;cursor:pointer}
button[aria-pressed=true]{border-color:var(--mark);color:var(--mark);font-weight:600}
input{flex:1;min-width:160px;accent-color:var(--mark)}
.pics{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}figure{margin:0}img{width:100%;display:block;border-radius:4px}
@media (max-width:640px){.pics{grid-template-columns:1fr 1fr}}
figcaption{margin-bottom:6px}#say{font-size:17px;min-height:26px}#said{min-height:46px;color:var(--mark)}
svg{width:100%;max-width:760px;display:block}text{fill:var(--dim);font-size:12px}
.wrap{overflow-x:auto}table{border-collapse:collapse}td,th{padding:5px 14px 5px 0;text-align:left;border-bottom:1px solid var(--line);font-weight:400}th{color:var(--dim)}
</style>
<h1>Focusing a microscope image</h1>
<div class="row" id="samples"><span>Sample</span></div>
<div class="row" id="methods"><span>Method</span></div>
<p id="about"></p>
<div class="pics"><figure><figcaption>Start</figcaption><img id="first" alt="Starting image"></figure>
<figure><figcaption id="now"></figcaption><img id="img" alt="Current image"></figure>
<figure><figcaption>Best focus (hidden from the method)</figcaption><img id="best" alt="Best focus"></figure></div>
<div class="row"><button id="play">Play</button><input id="at" type="range" min="0" aria-label="Image number"></div>
<div id="say"></div><div id="said"></div>
<svg id="plot" viewBox="0 0 760 170" role="img" aria-label="Steps away from best focus, per image"></svg>
<h2>Final answers on these samples</h2>
<div class="wrap"><table id="table"></table></div>
<script>
const R=__RUNS__,BEST=__BEST__,$=i=>document.getElementById(i);
const M={rl:["RL agent",__MODEL__],
 learned:["New search","Bayesian search that has learned from 32 other samples how sharpness falls off around best focus. After every image it knows how sure it is, and stops at 80%. It never saw this sample."],
 learned_haiku:["New search + Haiku check","The same search, but before stopping, Claude Haiku checks the evidence and can ask for one more setting. It stops when the two together are 75% sure."],
 plain:["Search, no Claude","Bayesian search steered only by a sharpness formula. It jumps between settings to learn where the sharpest one is, so some images get worse on purpose."],
 grader:["Claude grader","The same search, plus Claude comparing each new image with the sharpest one so far."],
 advisor:["Claude advisor","The same search, plus Claude guessing where the sharpest setting is, after 4, 8 and 14 images."],
 both:["Claude grader + advisor","The same search with Claude in both roles."],
 trained:["Trained grader + advisor","The same search with your trained image model in both roles instead of Claude. It never saw these samples in training."],
 mixed:["Claude grader + trained advisor","Claude compares images; the trained image model guesses where the sharpest setting is, from the first 4 images."],
 grader_all:["Grader, full history","Claude compares each new image with the sharpest one so far, and also sees every earlier image with its settings and sharpness score."],
 advisor_all:["Advisor, full history","Claude guesses where the sharpest setting is after 4, 8 and 14 images, from every image so far with its settings and sharpness score."],
 both_all:["Both, full history","Claude in both roles, always seeing every image so far with its settings and sharpness score."]};
const V=Object.keys(BEST),K=Object.keys(M).filter(m=>R.some(e=>e.method==m));
let v=V[0],m=K.includes("learned")?"learned":K.includes("trained")?"trained":K.includes("both_all")?"both_all":K.includes("grader")?"grader":K[0],k=0,timer=0;
const get=(v,m)=>R.find(e=>e.volume==v&&e.method==m),away=f=>f.offset.reduce((s,q)=>s+Math.abs(q),0);
const steps=d=>d+" step"+(d==1?"":"s"),off=d=>d==0?"exactly the best focus":steps(d)+" away from the best focus";
function draw(){const e=get(v,m);
 [...$("samples").querySelectorAll("button")].forEach(b=>b.setAttribute("aria-pressed",b.value==v));
 [...$("methods").querySelectorAll("button")].forEach(b=>{b.setAttribute("aria-pressed",b.value==m);b.disabled=!get(v,b.value)});
 $("about").innerHTML=M[m][1];if(!e)return;
 const F=e.frames,n=F.length;k=Math.min(k,n-1);const f=F[k],d=away(f),end=f.move=="Answer",taken=m=="rl"?n:n-1;
 $("first").src=F[0].image;$("img").src=f.image;$("best").src=BEST[v];$("at").max=n-1;$("at").value=k;
 $("now").textContent=end?"Final answer":`Image ${k+1} of ${taken}`;
 $("say").textContent=end?`Final answer: ${off(d)}.`+(f.shown?` Same setting as image ${f.shown}.`:" Chosen without taking an image there.")
  :f.move=="Stop"?(m=="rl"?`Stops at ${off(d)}.`:`${steps(d)} away. That was the last image.`):`${steps(d)} away. Next: ${f.move}`;
 $("said").replaceChildren(...(f.said||[]).map(t=>{const p=document.createElement("div");p.textContent=t;return p}));
 const all=K.map(q=>get(v,q)).filter(Boolean),N=Math.max(...all.map(q=>q.frames.length)),top=Math.max(...all.flatMap(q=>q.frames.map(away)),1);
 const x=i=>40+i*(700/Math.max(N-1,1)),y=q=>138-q*(112/top),line=(q,s)=>`<polyline fill="none" ${s} points="${q.frames.map((f,i)=>x(i)+","+y(away(f))).join(" ")}"/>`;
 $("plot").innerHTML=`<text x="0" y="12">Steps away from best focus (grey: the other methods)</text><text x="14" y="${y(top)+4}">${top}</text><text x="14" y="142">0</text>
 <line x1="40" x2="740" y1="138" y2="138" stroke="var(--line)"/>`+all.filter(q=>q!=e).map(q=>line(q,'stroke="var(--dim)" stroke-opacity=".3" stroke-width="1.5"')).join("")+line(e,'stroke="var(--mark)" stroke-width="2.5"')+
 `<circle cx="${x(k)}" cy="${y(d)}" r="6" fill="var(--mark)"/><text x="40" y="160">Image 1</text><text x="${x(n-1)}" y="160" text-anchor="end">Final answer</text>`}
function stop(){clearInterval(timer);timer=0;$("play").textContent="Play"}
function play(){if(timer)return stop();const n=get(v,m).frames.length-1;if(k==n)k=0;draw();$("play").textContent="Pause";
 timer=setInterval(()=>{if(k<n){k++;draw()}if(k==n)stop()},900)}
const add=(box,value,text,f)=>{const b=document.createElement("button");b.value=value;b.textContent=text;b.onclick=()=>{stop();f(value);k=0;draw()};$(box).append(b)};
V.forEach(q=>add("samples",q,q.replace("vol_",""),x=>v=x));K.forEach(q=>add("methods",q,M[q][0],x=>m=x));
$("table").innerHTML="<tr><th>Method</th>"+V.map(q=>`<th>Sample ${q.replace("vol_","")}</th>`).join("")+"<th>Exact</th></tr>"+
 K.map(q=>{const c=V.map(s=>get(s,q));return `<tr><td>${M[q][0]}</td>`+c.map(e=>`<td>${!e?"not run":e.final==0?"Exact":steps(e.final)+" off"}</td>`).join("")+`<td>${c.filter(e=>e&&e.final==0).length} of ${c.filter(Boolean).length}</td></tr>`}).join("");
$("at").oninput=e=>{stop();k=+e.target.value;draw()};$("play").onclick=play;draw();
</script></html>
"""

if __name__ == "__main__":
    main()
