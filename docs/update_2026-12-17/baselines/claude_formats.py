"""Ways of showing Claude the evidence, each copied from a published method, and a cheap test of them.

    python -m baselines.claude_formats grader --max-usd 4.5
    python -m baselines.claude_formats advisor --max-usd 1

Grader formats (all show just the two images being compared):

* ``pair``     the original prompt.
* ``swap``     asked in both orders and averaged: MT-Bench judge (arXiv 2306.05685), 2AFC (2402.01162).
* ``analyse``  describe each image, then choose: RL-VLM-F (arXiv 2402.03681).
* ``zoom``     whole image plus an enlarged crop of the same spot: ViCrop (arXiv 2502.17422).
* ``fft``      image plus its power spectrum, the classical SEM focus/astigmatism cue.
* ``table``    earlier settings and scores as text sorted worst to best: OPRO (arXiv 2309.03409).

The test uses comparisons that plain searches really face, on the 36 samples outside the demo.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

from baselines import claude_agents as C  # noqa: E402

DEMO = ("vol_11", "vol_20", "vol_25", "vol_32")
FORMATS = ("pair", "swap", "analyse", "zoom", "fft", "table")
SEARCH = dict(measure="tenengrad", noise=0.1, ucb=2.0, images=24)

GOAL = """Which image is closer to perfect focus?

Judge fine detail: crisp edges and small features that are resolved in one image and smeared in the \
other. Directional smearing means astigmatism and counts as worse. Ignore brightness, contrast and \
noise grain, which do not indicate focus. `confidence` is your probability, from 0.5 to 1, that your \
choice is right; use 0.5 when you cannot tell."""
INTRO = """These are two scanning electron microscope images, A then B, of the same area of one sample. \
Only the focus and astigmatism settings differ. """
NOTES = {
    "pair": "", "swap": "",
    "analyse": "First describe the finest detail you can make out in A, then in B, then how they differ in focus, "
               "each in one short sentence. ",
    "zoom": "Each image is followed by an enlarged crop of the same spot, to show fine detail. ",
    "fft": "Each image is followed by its power spectrum on a log scale, low frequencies in the middle. A bright area "
           "that reaches farther out means more fine detail, so better focus. A stretched rather than round bright area "
           "usually means astigmatism, though a sample with a strong texture direction can also cause it. ",
    "table": "",
}


def _png(a, scale):
    from PIL import Image

    im = Image.fromarray(a)
    buf = io.BytesIO()
    im.resize((round(scale * im.width), round(scale * im.height)), Image.BICUBIC).save(buf, "PNG")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                        "data": base64.standard_b64encode(buf.getvalue()).decode()}}


def spectrum(a, n=128):
    """Log power spectrum averaged over tiles, from the noise floor (black) to the strongest detail (white)."""
    a, w = a.astype(float), np.outer(np.hanning(n), np.hanning(n))
    starts = np.linspace(0, a.shape[0] - n, 6).astype(int)
    tiles = [a[i:i + n, j:j + n] for i in starts for j in starts]
    p = np.log(np.mean([np.abs(np.fft.fftshift(np.fft.fft2((t - t.mean()) * w))) ** 2 for t in tiles], 0) + 1e-9)
    lo = np.percentile(p, 20)
    return np.uint8(255 * np.clip((p - lo) / (p.max() - lo), 0, 1))


def busiest(a, b, n=128, step=26):
    """Top-left corner of the window with the most structure in the two images together."""
    from scipy.ndimage import gaussian_filter

    g = sum(gaussian_filter(x.astype(float), 2) for x in (a, b))
    spots = [(i, j) for i in range(0, g.shape[0] - n + 1, step) for j in range(0, g.shape[1] - n + 1, step)]
    return max(spots, key=lambda s: g[s[0]:s[0] + n, s[1]:s[1] + n].var())


def table_text(positions, scores):
    """Settings and scores, rounded, worst first, so the best come last (OPRO's order)."""
    start = np.asarray(positions[0])
    rows = [f"focus {z:+d}, astigmatism x {x:+d}, astigmatism y {y:+d}: {100 * s / scores[0]:.0f}"
            for s, (z, x, y) in sorted((s, tuple(int(v) for v in np.asarray(p) - start))
                                       for p, s in zip(positions, scores))]
    return "\n".join(rows)


def grader_question(fmt, images, a, b, positions=None, scores=None):
    """Content and schema asking whether A (at setting a) or B (at setting b) is better focused."""
    content, arrays = [], [images.array(p) for p in (a, b)]
    corner = busiest(*arrays) if fmt == "zoom" else None
    for name, pos, arr in zip("AB", (a, b), arrays):
        label = f"Image {name}:"
        if fmt == "table":
            z, x, y = (int(v) for v in np.asarray(pos) - positions[0])
            label = (f"Image {name} (focus {z:+d}, astigmatism x {x:+d}, astigmatism y {y:+d}, "
                     f"score {100 * scores[positions.index(tuple(pos))] / scores[0]:.0f}):")
        content += [C._text(label), _png(arr, 1 if fmt == "zoom" else 2)]
        if fmt == "zoom":
            i, j = corner
            content += [C._text(f"Enlarged crop of {name}:"), _png(arr[i:i + 128, j:j + 128], 5)]
        if fmt == "fft":
            content += [C._text(f"Power spectrum of {name}:"), _png(spectrum(arr), 3)]
    extra = NOTES[fmt]
    if fmt == "table":
        extra = ("Offsets are knob positions from where the search started. Scores come from a sharpness formula (the start "
                 "is 100, higher is sharper), which is reliable near best focus but can mislead when images are very "
                 "blurry or noisy. All settings tried so far, worst score first:\n" + table_text(positions, scores) + "\n\n")
    schema = C.GRADE_SCHEMA
    if fmt == "analyse":
        note = {"type": "string"}
        schema = C._object(detail_in_A=note, detail_in_B=note, difference=note, **C.GRADE_SCHEMA["properties"])
    return [*content, C._text(INTRO + extra + GOAL)], schema


def p_first(answer) -> float:
    if answer is None:
        return 0.5
    p = float(np.clip(answer["confidence"], 0.5, 0.99))
    return p if answer["sharper"] == "A" else 1 - p


def searches():
    """One plain search per non-demo sample: (volume, positions, scores, center)."""
    from baselines.agentic_bo import agentic_bo
    from baselines.episode import run_episode

    sim, table, center = C._setup()
    rng, out = np.random.default_rng(7), []
    for v in (v for v in sim.volume_ids if v not in DEMO):
        far = [o for o in sim.start_offsets(v) if sum(map(abs, o)) >= 4]
        start, c, seen = center(v) + far[int(rng.integers(len(far)))], center(v), []

        def method(ep, params, r):
            read = ep.value
            ep.value = lambda name, pos: seen.append((tuple(int(k) for k in pos), float(read(name, pos)))) or seen[-1][1]
            return agentic_bo(ep, params, r)

        run_episode(method, SEARCH, v, table(v), tuple(start), 25, np.random.default_rng(0))
        out.append((v, [p for p, _ in seen], [s for _, s in seen], c))
    return sim, out


def grader_pairs(runs, seed=0):
    """Per sample, newest-against-favourite comparisons: one the newest should win, one it should lose."""
    rng, out = np.random.default_rng(seed), []
    for v, pos, score, c in runs:
        away = [int(np.abs(np.asarray(p) - c).sum()) for p in pos]
        options = {True: [], False: []}
        for k in range(4, len(pos)):
            fav = int(np.argmax(score[:k]))
            if away[k] != away[fav]:
                options[away[k] < away[fav]].append((k, fav))
        for better, o in options.items():
            if o:
                k, fav = o[int(rng.integers(len(o)))]
                out.append((v, pos[: k + 1], score[: k + 1], pos[k], pos[fav], better, score[k] > score[fav], bool(rng.integers(2))))
    return out


def _ask_all(claude, questions):
    def one(q):
        try:
            return claude.ask(*q)
        except C.BudgetReached:
            return "stopped"

    with ThreadPoolExecutor(6) as pool:
        return list(pool.map(one, questions))


def test_grader(claude, formats, limit):
    sim, runs = searches()
    pairs = grader_pairs(runs)[:limit]
    truth = np.array([p[5] for p in pairs])
    print(f"{len(pairs)} pairs; sharpness formula right {100 * np.mean([p[5] == p[6] for p in pairs]):.0f}%", flush=True)
    saved = {"truth": truth.tolist(), "formula": [bool(p[6]) for p in pairs], "volume": [p[0] for p in pairs]}
    for fmt in formats:
        before, qs = claude.spent, []
        for v, pos, score, new, fav, _, _, flip in pairs:
            im = C.Images(sim, v, next(r[3] for r in runs if r[0] == v))
            order = (fav, new) if flip else (new, fav)
            qs.append(grader_question(fmt, im, *order, pos, score))
            if fmt == "swap":
                qs.append(grader_question(fmt, im, *order[::-1], pos, score))
        ans = _ask_all(claude, qs)
        if "stopped" in ans:
            print(f"{fmt}: stopped at the ${claude.max_usd:.2f} limit")
            break
        p = np.array([p_first(a) for a in ans])
        if fmt == "swap":
            p = (p[::2] + 1 - p[1::2]) / 2
        flip = np.array([x[7] for x in pairs])
        p = np.where(flip, 1 - p, p)
        ok = np.where(p == 0.5, 0.5, (p > 0.5) == truth)
        loss = -np.log(np.where(truth, p, 1 - p))
        saved[fmt] = p.tolist()
        print(f"{fmt:8s} right {100 * ok.mean():.0f}%  log loss {loss.mean():.3f}  ${claude.spent - before:.2f}", flush=True)
    (claude.store / "grader_formats.json").write_text(json.dumps(saved), encoding="utf-8")


def advisor_question(fmt, images, positions, scores, best=3):
    start = np.asarray(positions[0])
    name = lambda p: "focus {:+d}, astigmatism x {:+d}, astigmatism y {:+d}".format(*(int(v) for v in np.asarray(p) - start))
    if fmt == "recent":  # the original: the start and the last four, no scores
        content = []
        for p in [positions[0], *positions[1:][-4:]]:
            content += [C._text("Offsets: " + name(p)), images.block(p)]
        return [*content, C._text(C.ADVISE)], C.ADVISE_SCHEMA
    top = sorted(np.argsort(scores)[::-1][:best], key=lambda i: scores[i])
    content = []
    for i in top:
        content += [C._text(f"{name(positions[i])} (score {100 * scores[i] / scores[0]:.0f}):"), _png(images.array(positions[i]), 2),
                    C._text("Its power spectrum:"), _png(spectrum(images.array(positions[i])), 3)]
    text = (C.ADVISE.split("\n\n")[0] + "\n\nAbove are the sharpest images so far of one sample area, best last, each followed by its "
            "power spectrum (low frequencies in the middle; stretched means astigmatism). Below are all settings tried so far as "
            "offsets from where the search started, with a sharpness score from a formula (the start is 100), worst first:\n"
            + table_text(positions, scores) + "\n\nEstimate the offsets of the sharpest setting. It is usually within about 4 "
            "positions of the start on each knob, and may lie outside the settings tried. For each knob also give `sd`, your "
            "honest standard deviation in positions: about 1 if the evidence clearly shows it, 3 if you are guessing.")
    return [*content, C._text(text)], C.ADVISE_SCHEMA


def test_advisor(claude, seen=8):
    sim, runs = searches()
    err = lambda guess, c: float(np.abs(np.asarray(guess, float) - c).mean())
    best = [err(pos[int(np.argmax(sc[:seen]))], c) for _, pos, sc, c in runs]
    print(f"after {seen} images, {len(runs)} samples. Average error per knob: guessing the start "
          f"{np.mean([err(pos[0], c) for _, pos, _, c in runs]):.2f}, guessing the sharpest image so far {np.mean(best):.2f}")
    for fmt in ("recent", "best+table"):
        before = claude.spent
        ans = _ask_all(claude, [advisor_question(fmt, C.Images(sim, v, c), pos[:seen], sc[:seen]) for v, pos, sc, c in runs])
        if "stopped" in ans:
            print(f"{fmt}: stopped at the ${claude.max_usd:.2f} limit")
            break
        e = np.array([err(np.asarray(pos[0]) + [a[k]["offset"] for k in "zxy"], c) for a, (_, pos, _, c) in zip(ans, runs)])
        print(f"{fmt:10s} {e.mean():.2f}  better than the sharpest image so far on {np.sum(e < np.array(best))}, "
              f"worse on {np.sum(e > np.array(best))}  ${claude.spent - before:.2f}", flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("role", choices=("grader", "advisor"))
    p.add_argument("--formats", nargs="+", default=FORMATS)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--max-usd", type=float, default=4.5)
    args = p.parse_args(argv)
    claude = C.Claude(args.max_usd)
    test_grader(claude, args.formats, args.limit) if args.role == "grader" else test_advisor(claude)
    print(claude.report())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
