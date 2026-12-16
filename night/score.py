"""The one scoring script (PLAN.md step 1a). Every number we report comes from here. Rules: SCORING.md.

    python score.py new                         # choosing days only: use this while tuning (about 5 seconds)
    python score.py new --vs v2_stencil         # compare two controllers on identical episodes
    python score.py new --volumes               # add the per-volume table
    python score.py new --final                 # also the scoring days and all 40: once per candidate, at the end
    python score.py "cross2|c" --file out/j22_final/R.npz      # any controller saved in the standard layout

Input is saved episode arrays, not a live controller. A job saves one array per volume (one row per start, in the order
of env.table(vol).starts(); columns in RESULTS_GUIDE.md) in an .npz under the key
    <name>|<scheme>|<budget>__<vol>        scheme: lso (days held out) or cv5 (5 folds); budget: 50 and 25
From a job, call score.report(name, score.load(name, file)) to print the same report.

Days are split in two (decided 16 December 2026). Settings are tuned on the choosing days only. The scoring days are
hidden unless --final is given, and every run is appended to out/score_log.jsonl so the list of variants tried is kept.
"""
import argparse
import json
import sys
import time
import numpy as np
import nlib as L
from nlib import env

CHOOSING_DAYS = ("03-29", "08-24", "10-08", "10-31")       # vol_01-07, 14-15, 18-24, 32-40 (25 volumes)
SCORING_DAYS = ("04-03", "08-27", "10-29")                 # vol_08-13, 16-17, 25-31 (15 volumes)
HARD3 = ("vol_14", "vol_16", "vol_17")
RASTER = tuple(env.ALL_VOLS[:13])                          # recorded in raster order; the rest from the optimum outward
SCHEMES = (("lso", "Days held out"), ("cv5", "5 folds"))
LOG = L.OUT / "score_log.jsonl"

# Controllers already saved overnight. Value: (file under out/, {scheme: {budget: key prefix}}).
ALIASES = {
    "v2_stencil": ("j01_clean/R.npz", {"lso": {50: "lso_legacy"}, "cv5": {50: "legacy", 25: "legacy_b25"}}),
    "new": ("j22_final/R.npz", "cross2|b"),                # difference-only jump, sharper AND order-blind ranker
    "new_stencil": ("j22_final/R.npz", "cross2|d"),        # the same plus the stencil second opinion (provisional)
}


def vols_of(days):
    return [v for v in env.ALL_VOLS if L.DATE_OF[v] in days]


def load(name, file=None):
    """Returns {scheme: {budget: {vol: R}}} with whatever is saved; missing combinations are left out."""
    keys = None
    if file is None:
        if name not in ALIASES:
            sys.exit(f"'{name}' is not a known name ({', '.join(ALIASES)}). Give --file <npz> for anything else.")
        file, keys = ALIASES[name]
        file = L.OUT / file
    if keys is None or isinstance(keys, str):
        pre = keys or name
        keys = {s: {b: f"{pre}|{s}|{b}" for b in (50, 25)} for s, _ in SCHEMES}
    z = np.load(file)
    have = set(z.files)
    out = {}
    for s, d in keys.items():
        for b, pre in d.items():
            if all(f"{pre}__{v}" in have for v in env.ALL_VOLS):
                out.setdefault(s, {})[b] = {v: z[f"{pre}__{v}"] for v in env.ALL_VOLS}
    if not any(50 in d for d in out.values()):
        sys.exit(f"No 50-step episodes for '{name}' in {file}. Expected keys like '{name}|lso|50__vol_01'.")
    return out


def stats(Rv, vols, n_boot=2000):
    """Episode-weighted numbers over the given volumes, with a 95% interval from resampling volumes."""
    vols = [v for v in vols if v in Rv]
    if not vols:
        return None
    A = np.vstack([Rv[v] for v in vols])
    ok = A[:, 0] == 0
    k = np.array([(Rv[v][:, 0] == 0).sum() for v in vols], float)
    n = np.array([len(Rv[v]) for v in vols], float)
    idx = np.random.default_rng(0).integers(0, len(vols), (n_boot, len(vols)))
    lo, hi = np.percentile(k[idx].sum(1) / n[idx].sum(1), [2.5, 97.5])
    return {"vols": len(vols), "n": int(len(A)), "exact": float(ok.mean()), "lo": float(lo), "hi": float(hi),
            "macro": float(np.mean(k / n)), "steps": float(A[:, 1].mean()), "left": float((A[:, 0] == 2).mean()),
            "out_of_steps": float((A[:, 0] == 3).mean()), "imaged_failed": float((~ok & (A[:, 11] == 1)).mean())}


def by_distance(Rv, vols):
    """Exact success and steps by start distance (largest offset on any knob)."""
    A = np.vstack([Rv[v] for v in vols])
    d = np.concatenate([np.abs(env.table(v).starts()).max(1) for v in vols])
    return [(int(k), int((d == k).sum()), float((A[d == k, 0] == 0).mean()), float(A[d == k, 1].mean())) for k in np.unique(d)]


def _row(label, hold, S, S25):
    if S is None:
        return [label, hold, "not run", "", "", "", "", "", ""]
    return [label, hold, f"{S['n']:,} / {S['vols']}", f"**{L.pct(S['exact'])}** ({L.pct(S['lo'])} to {L.pct(S['hi'])})", L.pct(S["macro"]),
            f"{S['steps']:.2f}", L.pct(S25["exact"]) if S25 else "not run", L.pct(S["left"], 2), L.pct(S["imaged_failed"])]


HEAD = ["Volumes", "Held out", "Episodes / volumes", "Exact success (95% interval)", "Mean over volumes", "Mean steps",
        "Success at 25 steps", "Left area", "Imaged optimum, still failed"]


def report(name, D, vs=None, final=False, volumes=False, log=True):
    """Print the standard report. D and vs[1] come from load(). Returns the text."""
    t0 = time.time()
    groups = [("Choosing days", vols_of(CHOOSING_DAYS))]
    if final:
        groups += [("Scoring days", vols_of(SCORING_DAYS)), ("All 40", list(env.ALL_VOLS))]
    seen = [v for _, g in groups for v in g] if not final else list(env.ALL_VOLS)
    n_steps = 3 + bool(vs) + bool(volumes)
    step = iter(range(1, n_steps + 1))
    say = lambda s: print(f"[score {next(step)}/{n_steps}] {s} ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
    txt = f"# Score: {name}" + (f" compared with {vs[0]}" if vs else "") + "\n\n"
    txt += ("Scoring days and all 40 are shown (--final). Do not tune on this output.\n\n" if final else
            "Choosing days only (25 volumes). Tune on these; run --final once at the end.\n\n")

    say("headline")
    rows, rec = [], {}
    for lab, g in groups:
        for s, sl in SCHEMES:
            S = stats(D[s][50], g) if 50 in D.get(s, {}) else None
            S25 = stats(D[s][25], g) if 25 in D.get(s, {}) else None
            rows.append(_row(lab, sl, S, S25))
            if S:
                rec[f"{lab}|{s}"] = {"exact": round(S["exact"], 5), "steps": round(S["steps"], 4), "exact25": round(S25["exact"], 5) if S25 else None}
    head = "Scoring days, days held out" if final else "Choosing days, days held out"
    txt += f"## Headline\n\nThe number to quote is the first '{head}' row. 50-step budget.\n\n" + L.md_table(HEAD, rows) + "\n"

    say("breakdowns")
    s0 = "lso" if 50 in D.get("lso", {}) else "cv5"
    Rv = D[s0][50]
    sub = [("Raster-ordered (vol_01 to 13)", [v for v in seen if v in RASTER]), ("Shell-ordered (vol_14 to 40)", [v for v in seen if v not in RASTER]),
           ("Without vol_14, 16, 17 (information only)", [v for v in seen if v not in HARD3])]
    rows = []
    for lab, g in sub:
        S = stats(Rv, g)
        rows.append([lab, f"{S['n']:,} / {S['vols']}", f"{L.pct(S['exact'])} ({L.pct(S['lo'])} to {L.pct(S['hi'])})", L.pct(S["macro"]), f"{S['steps']:.2f}",
                     L.pct(S["left"], 2), L.pct(S["imaged_failed"])])
    txt += (f"## Breakdowns ({dict(SCHEMES)[s0].lower()}, 50 steps, {'all 40' if final else 'choosing days'})\n\n"
            + L.md_table(["Group", "Episodes / volumes", "Exact success (95% interval)", "Mean over volumes", "Mean steps", "Left area", "Imaged optimum, still failed"], rows))
    txt += "\n" + L.md_table(["Start distance (steps)", "Episodes", "Exact success", "Mean steps"],
                             [[k, f"{n:,}", L.pct(e), f"{st:.2f}"] for k, n, e, st in by_distance(Rv, seen)]) + "\n"

    if vs:
        say(f"comparison with {vs[0]}")
        rows = []
        scope = "all 40" if final else "choosing days"
        for lab, g in groups + [(f"Raster-ordered, {scope}", [v for v in seen if v in RASTER]), (f"Shell-ordered, {scope}", [v for v in seen if v not in RASTER])]:
            for s, sl in SCHEMES:
                if 50 not in D.get(s, {}) or 50 not in vs[1].get(s, {}):
                    rows.append([lab, sl, "not run", "", "", ""])
                    continue
                a, b = {v: D[s][50][v] for v in g}, {v: vs[1][s][50][v] for v in g}
                de, lo, hi, di, ilo, ihi, nb, nw = L.boot_diff(a, b)
                verdict = "not distinguishable" if lo <= 0 <= hi else (f"{name} better" if de > 0 else f"{vs[0]} better")
                rows.append([lab, sl, f"{100 * de:+.1f} points ({100 * lo:+.1f} to {100 * hi:+.1f})", f"{di:+.2f} ({ilo:+.2f} to {ihi:+.2f})", f"{nb} / {nw}", verdict])
                rec[f"{lab}|{s}|diff"] = {"exact": round(float(de), 5), "lo": round(float(lo), 5), "hi": round(float(hi), 5)}
        txt += (f"## {name} minus {vs[0]}\n\nSame episodes. Intervals are 95%, from resampling volumes.\n\n"
                + L.md_table(["Volumes", "Held out", "Exact success", "Mean steps", "Volumes better / worse", "Verdict"], rows) + "\n")

    if volumes:
        say("per-volume table")
        fold = {v: n for n, _, va in L.splits("cv5") for v in va}
        cell = lambda s, b, v: (f"{100 * (D[s][b][v][:, 0] == 0).mean():.0f}% / {D[s][b][v][:, 1].mean():.1f}" if b in D.get(s, {}) else "not run")
        rows = [[v, L.DATE_OF[v], "choosing" if L.DATE_OF[v] in CHOOSING_DAYS else "scoring", fold[v], "raster" if v in RASTER else "shell",
                 len(env.table(v).starts()), cell("lso", 50, v), cell("cv5", 50, v), cell("lso", 25, v)] for v in seen]
        txt += ("## By volume\n\nExact success / mean steps.\n\n"
                + L.md_table(["Volume", "Day", "Role", "Fold", "Order", "Episodes", "Days held out", "5 folds", "Days held out, 25 steps"], rows) + "\n")

    say("log")
    if log:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "name": name, "vs": vs[0] if vs else None, "final": final, "numbers": rec}) + "\n")
        n_final = sum(1 for ln in open(LOG, encoding="utf-8") if (j := json.loads(ln))["name"] == name and j["final"])
        if final and n_final > 1:
            txt += f"**Note:** --final has now been run {n_final} times for '{name}'. The scoring days are meant to be run once per candidate.\n"
    print(txt)
    return txt


def main():
    ap = argparse.ArgumentParser(description="Score a controller from its saved episodes (rules: SCORING.md).")
    ap.add_argument("name", help=f"a saved controller ({', '.join(ALIASES)}) or, with --file, the key prefix in that file")
    ap.add_argument("--file", help="npz of episode arrays with keys <name>|<scheme>|<budget>__<vol>")
    ap.add_argument("--vs", help="second controller to compare against, on identical episodes")
    ap.add_argument("--vs-file", help="npz for --vs (default: same rule as the first)")
    ap.add_argument("--final", action="store_true", help="also show the scoring days and all 40 (once per candidate)")
    ap.add_argument("--volumes", action="store_true", help="add the per-volume table")
    ap.add_argument("--md", help="also write the report to this file")
    ap.add_argument("--no-log", action="store_true", help="do not append to out/score_log.jsonl (for checks of this script)")
    a = ap.parse_args()
    D = load(a.name, a.file)
    vs = (a.vs, load(a.vs, a.vs_file or (a.file if a.vs not in ALIASES else None))) if a.vs else None
    txt = report(a.name, D, vs, a.final, a.volumes, not a.no_log)
    if a.md:
        open(a.md, "w", encoding="utf-8").write(txt)


if __name__ == "__main__":
    main()
