"""Assemble night/REPORT.md from the job fragments in out/<job>/section.md (+ quirks.md) and the ledger."""
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT, JOBS = HERE / "out", HERE / "jobs"
THEMES = {
    "1": "1. Ground truth and ceilings: where the points and the images go",
    "2": "2. What each frame tells us (initial exploration)",
    "3": "3. The position estimate and its confidence (the jump)",
    "4": "4. Comparing images and deciding to stop (final search)",
    "5": "5. End to end: success against images",
    "6": "6. Raw pixels (GPU track)",
}


def main():
    led = [json.loads(l) for l in (OUT / "ledger.jsonl").read_text().splitlines()] if (OUT / "ledger.jsonl").exists() else []
    done = {l["job"] for l in led}
    lines = ["# Overnight survey report", "",
             f"Last updated {time.strftime('%Y-%m-%d %H:%M:%S')} (rebuilt automatically after every job).", "",
             "**Start with `README.md` in this folder: it has the short version, three corrections to this report, and the scoring plan.** \"Images\" in this report means steps.", "",
             "**The synthesis (what to take away, and what to do next) is the last section of this file.** The section before it lists the dataset quirks. "
             "The protocol directly below applies to every number.", ""]
    if (HERE / "HEADER.md").exists():
        lines += [(HERE / "HEADER.md").read_text(encoding="utf-8"), ""]
    lines += ["## Job status", "", "| Job | Lane | State | Started | Ended | Minutes | Limit (min) |", "|---|---|---|---|---|---|---|"]
    for l in led:
        lines.append(f"| {l['job']} | {l['lane']} | {l['state']} | {l['start']} | {l['end']} | {l['minutes']} | {l['limit_min']:.0f} |")
    for lane in ("cpu", "gpu"):
        sf = OUT / f"status_{lane}.json"
        if sf.exists():
            s = json.loads(sf.read_text())
            if s.get("job"):
                lines.append(f"| {s['job']} | {lane} | RUNNING, {s.get('elapsed_min')} min so far: `{s.get('last_line', '')}` | {s.get('started')} | | | {s.get('limit_min'):.0f} |")
    for j in sorted(JOBS.glob("*.json")):
        if j.stem not in done and not any(json.loads(sf.read_text()).get("job") == j.stem for sf in OUT.glob("status_*.json")):
            jj = json.loads(j.read_text())
            lines.append(f"| {j.stem} | {j.stem.split('_')[0]} | queued | | | | {jj.get('timeout_min', 30)} |")
    lines.append("")
    secs = {}
    for f in sorted(OUT.glob("*/section.md")):
        txt = f.read_text(encoding="utf-8")
        th = txt.split("theme:")[1].split("-->")[0].strip() if "theme:" in txt else "9"
        secs.setdefault(th, []).append(txt.split("-->", 1)[1].strip() if "-->" in txt else txt)
    for th, title in THEMES.items():
        lines += [f"## {title}", ""]
        lines += [s + "\n" for s in secs.get(th, ["_No results yet._"])]
    lines += ["## Dataset quirks (reported, NOT exploited)", "",
              "No controller or model in the survey is given any of these on purpose, and no rule uses them. The first entry is different in kind: a learned model can pick it up from the images, so it was measured and controlled for.", ""]
    q = [f.read_text(encoding="utf-8") for f in sorted(OUT.glob("*/quirks.md"))]
    if (HERE / "QUIRKS_STATIC.md").exists():
        q.insert(0, (HERE / "QUIRKS_STATIC.md").read_text(encoding="utf-8"))
    if (HERE / "QUIRKS_NEW.md").exists():
        q.insert(0, (HERE / "QUIRKS_NEW.md").read_text(encoding="utf-8"))
    lines += q or ["_No measurements yet._"]
    lines += ["", "## Synthesis", ""]
    lines.append((HERE / "SYNTHESIS.md").read_text(encoding="utf-8") if (HERE / "SYNTHESIS.md").exists() else "_Written when the queue finishes._")
    (HERE / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
