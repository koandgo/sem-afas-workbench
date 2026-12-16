"""Our search run live in the repo's official simulator, against the saved table replays. Same starts."""
import csv, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "local/afas-package/bayes_search")]
PER = int(sys.argv[1]) if len(sys.argv) > 1 else 2


def one(job):
    import search as S
    from sem_fastgym.features import steer_lmin
    from sem_fastgym.simulator import SEMSimulator, EpisodeDone
    v, rows = job; out = []
    sim = SEMSimulator(R / "data/sem_fastgym_v1", volume_ids=[v], max_steps=25, open_world_margin=2)
    tab = S.scores(v); M = S.MARGIN
    for at in rows:
        half = S.best(v); first = sim.reset(volume_id=v, start=tuple(a - h for a, h in zip(at, half)))
        gap, asked = [], []
        def image(off):
            off = tuple(int(a) for a in off)
            img = first if not asked else sim.acquire(*off)
            asked.append(off); s = steer_lmin(img)
            gap.append(abs(s / float(tab[tuple(a + o + M for a, o in zip(at, off))]) - 1))
            return float(np.log(s + 1e-12))
        back = 0
        try:
            ans = S.search(image, S.training_samples(v), {"stop": .8})
            if asked[-1] != ans: back = 1; sim.acquire(*ans)
            res = sim.stop()
        except EpisodeDone: res = sim.result
        r = S.run(v, at, 25, {"stop": .8})
        out.append(dict(v=v, at=at, live=res.outcome, live_steps=res.steps, replay=r["outcome"], replay_steps=r["images"], back=back,
                        same=[tuple(a + o for a, o in zip(at, f)) for f in asked] == r["settings"], gap=max(gap)))
    return out


if __name__ == "__main__":
    rows = {}
    for r in csv.DictReader(open(R / "outputs/fixed_starts_100.csv")):
        if int(r["order"]) <= PER: rows.setdefault(r["volume_id"], []).append(tuple(int(r[k]) for k in ("iz", "ix", "iy")))
    saved = {(r["volume_id"], int(r["start_z"]), int(r["start_x"]), int(r["start_y"])): r for r in csv.DictReader(open(R / "local/afas-package/bayes_search/results/per_start.csv"))}
    t, out = time.time(), []
    with Pool(4) as p:
        for o in p.imap_unordered(one, rows.items()):
            out += o; print(len(out), f"{time.time() - t:.0f}s", flush=True)
    json.dump(out, open(R / "outputs/claude_agents/official_check.json", "w"))
    n = len(out); ok = lambda k: sum(r[k] == "success" for r in out)
    print("searches", n, "| same settings imaged", sum(r["same"] for r in out), "| same outcome", sum(r["live"] == r["replay"] for r in out))
    print("exact: live", ok("live"), "replay", ok("replay"), "saved", sum(int(saved[(r["v"], *r["at"])]["search80_cap25_ok"]) for r in out))
    print("images: live", np.mean([r["live_steps"] for r in out]), "replay", np.mean([r["replay_steps"] for r in out]), "saved", np.mean([int(saved[(r["v"], *r["at"])]["search80_cap25_images"]) for r in out]), "| had to go back", sum(r["back"] for r in out))
    print("largest score difference", max(r["gap"] for r in out))
    print("outcome differs:", [r for r in out if r["live"] != r["replay"]])
