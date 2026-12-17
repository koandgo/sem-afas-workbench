"""The "Inputs" tab of the summary page: what maps are, and everything passed to each model."""
import sys; sys.path[:0] = ["."]
import numpy as np
from baselines import guided_search as G


def sharp_map(v):
    """Score as % of the best setting's, focus down and astigmatism x across, recorded images only."""
    t, c = G.table(v), G.center(v)
    f = np.asarray(t["measure__lmin"], float)[2:-2, 2:-2, 2:-2]
    return 100 * f[:, :, c[2]] / f[tuple(c)]


def heat(v, title):
    m = sharp_map(v); h = len(m) // 2
    head = "<tr><td></td>" + "".join(f"<th>{j - h:+d}</th>" if j != h else "<th>0</th>" for j in range(len(m))) + "</tr>"
    sign = lambda k: f"{k:+d}" if k else "0"
    cell = lambda i, j: (f'<td style="background:color-mix(in srgb,var(--mark) {min(m[i, j], 100):.0f}%,var(--bg));color:var({"--bg" if m[i, j] >= 75 else "--fg"})" '
                         f'title="Focus {sign(i - h)}, astigmatism x {sign(j - h)}: {m[i, j]:.0f}% of the best score">{m[i, j]:.0f}</td>')
    body = "".join(f"<tr><th>{sign(i - h)}</th>" + "".join(cell(i, j) for j in range(len(m))) + "</tr>" for i in range(len(m)))
    return f'<figure><figcaption><b>{title}</b><br><small>Focus steps down the side, astigmatism x steps across the top</small></figcaption><table class="heat">{head}{body}</table></figure>'


def table(head, rows):
    return ('<div class="wide"><table class="in"><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table></div>")


SEARCH = [
    ("Start position", "Where the search begins. Only distances from it are used.", "Yes", "Yes", "Yes"),
    ("Sharpness score", "One number for each image it asks for (<code>lmin</code>, as a logarithm). It never sees the image.", "Yes, brightness left in", "Yes. Every run is done twice: brightness left in, and divided out", "Same as Known"),
    ("Step size", "One step is whatever the operator chose for that sample, 8 to 80 units. Moves therefore start out well scaled.", "Yes", "Yes", "Yes"),
    ("Sharpness maps", "Full maps from other samples, centered on their best settings.", "32 samples, some from the same day, with simulated edges", "Samples from other days only, recorded images only", "No"),
    ("Copies of the maps", "Each map mirrored along every knob (8 versions) and made flatter or steeper (0.75, 1 and 1.33 times).", "Yes", "Yes", "No"),
    ("General peak shapes", "Simple one-peak shapes of many widths, written down in advance instead of measured.", "No", "No", "Yes"),
    ("Guess about distance", "How far the best setting may be from the start.", "Likely within 4 steps, never more than 6", "None: any setting within 10 steps each way is equally likely", "Same as Known"),
    ("Grid sizes of other samples", "Used to judge the risk of asking for a setting outside the grid.", "Yes", "No", "No"),
    ("Settings outside the recorded range", "What happens when it asks for one.", "Simulated images for 2 steps, then the search fails", "Costs one image and only says that this setting is unavailable", "Same as Known"),
    ("Trust settings", "Expected score error 0.1, growing by 0.15 per unit of drop; score level unknown; evidence counts half.", "Tuned on 20 of the 40 samples", "Tuned on other days only", "Set in advance"),
    ("Stopping rule", "Image the favorite once it is 50% likely. Stop at 50% sure. Answer after 24 images at the latest.", "Yes", "Yes", "Yes"),
    ("Sample name, date, grid size, its own map, the true best setting", "Only the test code uses the name and date, to decide which samples to leave out.", "Not passed", "Not passed", "Not passed"),
]
SONNET = [
    ("How the job works", "Three knobs, one sharpest setting, scores drop on both sides of it, and errors on several knobs multiply.", "Yes", "Yes", "Yes"),
    ("Pictures", "Up to 4 candidate settings, if already imaged. 388 by 388 pixels, with contrast evened out.", "Yes", "Yes", "Yes"),
    ("Settings tried", "Every setting imaged so far, as steps from the favorite, with its score (favorite = 100).", "Yes, brightness left in", "Yes, both ways", "Yes, both ways"),
    ("Scores along each knob", "The same scores lined up per knob, with untried neighbors named.", "Yes", "Yes", "Yes"),
    ("The search's 4 likeliest settings", "Each with the probability the search gives it.", "Yes", "Yes", "Yes, from general shapes"),
    ("Typical score drops", "For example, one step off in focus usually leaves 70% of the best score.", "Measured on 20 samples", "Measured on other days", "No"),
    ("False peaks", "A warning that a second, false peak can happen.", "With typical distances", "General warning, no numbers", "General warning, no numbers"),
    ("\"Within about 4 steps of the start\"", "A fixed sentence in the prompt.", "Yes", "No", "No"),
    ("How far to trust the search", "Told that the search is right about as often as it says, but can be caught on a false peak.", "Yes", "Yes, once checked on other days", "Only if checked first"),
    ("Sample name, date, grid size, material, start position", "Sonnet isn't told which setting was the start.", "Not passed", "Not passed", "Not passed"),
]
PARTNER = [
    ("1. Jump", "Change in 134 image features between the start image and 6 test images, 2 steps each way on every knob", "804", "How far the start is from the best setting, on each knob"),
    ("2. Neighbor check", "Sharpness of the current image and of one neighbor: contrast divided by brightness", "2", "The neighbor must be sharper"),
    ("", "Change in the same 134 features between those two images, plus the direction of the step", "137", "Chance that the neighbor is closer to the best setting. It must be above 20%"),
    ("", "What was left over when the jump was rounded to whole steps", "3", "Which neighbor to try first"),
    ("3. Final check (optional)", "Change in the 134 features between the current image and all 6 neighbors together", "804", "Distance still left to go. Zero means stop"),
]
FEATURES = [
    ("Detail at each size", "20", "How much fine or coarse detail the image holds, in 20 size bands", "Yes"),
    ("Detail by size and direction", "96", "The same in 12 bands and 8 directions. Astigmatism shows up here", "Yes"),
    ("Stretch direction", "16", "Which way the blur is stretched, and how strongly, in 8 bands", "Yes"),
    ("Finest visible detail", "1", "The size at which detail disappears into noise", "Yes"),
    ("Contrast divided by brightness", "1", "Their sharpness score", "Yes"),
    ("Mean brightness, noise share, total power", "3", "Left out because they can follow recording order or brightness", "No"),
]
FAIR = [
    ("Learns from other samples", "Yes", "Yes. Needs training samples, so it can only run in the Known setting"),
    ("Same-day samples left out", "Not in the original scores; yes in the Known setting", "Scored both ways: 91.2% with them and 88.9% without (with the final check, 50-image limit, average of the 40 samples)"),
    ("Brightness", "Left in originally; now every run is done both ways", "Never passed in directly, and divided out of the sharpness score"),
    ("Recording order", "Can leak through brightness", "Removed from the neighbor check. Their notes list it as still open for the jump and partly for the final check"),
    ("Simulated images", "Used originally; no longer used in either setting", "Used: 84% of starts put at least one test image there. Their notes list this as open"),
    ("Magnification and step size", "Step size sets how far one step moves", "Not passed as numbers, but one step still means the operator's step"),
    ("Distance from the start", "Assumed small originally; no longer assumed", "Not stated, but the jump was trained only on starts 0 to 5 steps away on each knob, so it can't predict much further"),
]


def html():
    w = lambda v: np.mean([sharp_map(v)[k] for k in ((len(sharp_map(v)) // 2, len(sharp_map(v)) // 2 + d) for d in (-1, 1))])
    same = [v for v in (f"vol_{i:02d}" for i in range(18, 41)) if len(sharp_map(v)) == 9]
    narrow, wide = min(same, key=w), max(same, key=w)
    cols = ["Input", "What it is", "Original scores", "Known setting", "New setting"]
    return f"""
<h2>What a map is</h2>
<p>Each sample was photographed at every combination of focus and the two astigmatism settings. Give every one of those images a sharpness score and you have a map: it shows how fast sharpness falls off as you move away from the best setting.</p>
<p>The pictures show one flat slice of two real maps. 100 is the best setting. The full map has a third direction, astigmatism y, and holds 343 to 1,331 scores.</p>
<div class="maps">{heat(narrow, f"Sample {narrow[4:]}: sharpness falls off quickly")}{heat(wide, f"Sample {wide[4:]}: sharpness falls off slowly")}</div>
<p><b>How the search uses them.</b> It never sees the test sample's own map. It asks: "If this sample behaves like sample {wide[4:]} and the best setting is there, what score should I see here?" It does that for every map and every possible best setting. Each new image makes some of those guesses look better and others worse. The best setting that most of the surviving guesses agree on becomes the favorite.</p>
<h2>Two settings</h2>
<ul><li><b>Known:</b> the kind of sample is familiar. The search may learn from other samples, but only from ones recorded on other days.</li>
<li><b>New:</b> nothing like it has been seen before. Nothing from any other sample is passed in.</li></ul>
<p>Their early scores are at the top of the Results tab. "Original scores" below means the version behind the other scores on that tab, unless a table there says it was corrected.</p>
<h2>Everything passed to our search</h2>{table(cols, SEARCH)}
<h2>Everything passed to Sonnet</h2>
<p>Sonnet is asked only when the search has a favorite that it has imaged and thinks is at least 40% likely. Each question stands alone; it remembers nothing. It returns a probability for each of the 4 candidates and for "something else", plus the setting it would check next. Its view and the search's count equally.</p>{table(cols, SONNET)}
<h2>Everything passed to the SEM AFAS model</h2>
<p>This is the controller in the SEM AFAS repo, read from the code on the <code>jmgerac/night-survey</code> branch. It works in up to three stages, each with its own trained model.</p>{table(["Stage", "What goes in", "Numbers", "What comes out"], PARTNER)}
<p style="margin-top:14px">The features are measured on every image. The models only see how they <b>change</b> between two images, never the values of a single image. Sample name, date, magnification, step size and grid size are not passed in. An older version, <code>v2_stencil</code>, was also given brightness, magnification and step size.</p>{table(["Image feature", "What it measures", "Numbers", "Passed to the models"], [(a, c, b, d) for a, b, c, d in FEATURES])}
<h2>How the two compare on fairness</h2>{table(["Point", "Our search", "SEM AFAS model"], FAIR)}
<p style="margin-top:10px">Both sets of scores are replays from saved measurements. Only our search has also been checked live in the official simulator, from 400 starts.</p>
"""


if __name__ == "__main__":
    import json
    print(len(html())); A = json.load(open("outputs/claude_agents/vs_afas.json")); N = {v: int(np.prod(G.table(v)["grid_shape"])) for v in A["RL agent, 50"]}
    for k in ("AFAS stencil, 50", "AFAS stencil days out, 50"): print(k, sum(A[k][v][0] * N[v] for v in N) / sum(N.values()), np.mean([A[k][v][0] for v in N]))
