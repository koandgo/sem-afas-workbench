"""G3: the G2 pixel ranker trained for the 7 days-held-out splits (lso), order-blind in vol_14-40.

    python night2/g3_pixrank_lso.py --train [--only 08-24]   GPU: one network per held-out day (~23 min each, ~2.8 h)
    python night2/g3_pixrank_lso.py --eval                   CPU (2 threads): end to end on all 40 under lso (~25 min)
    python night2/g3_pixrank_lso.py --report                 tables (seconds)

Same network, inputs (each crop standardised by its own mean and std), pair choice (one-step single-knob moves, anchors
within 3 steps, sampled with weight 1/(1+L1)^2) and training length as g2_pixrank.py.  Order-blind: in vol_14-40 only
pairs inside one recording shell (same Chebyshev distance from the optimum), as v3_clean's rank_data; raster volumes
give all their pairs.  Each split trains only on the volumes of the other six days.

Rating tables: night2/out/g3/tab/<vol>.npz, key Ppix, shape (table rows, 6), the layout of P in finish/dump/<vol>.npz
(direction d = 2*axis + (0 for +1, 1 for -1); P(neighbour d closer than this row)); NaN where a synthetic margin frame is
involved.  Each volume's table comes from the network that did not see its day.
End to end uses J1's lso dumps (night2/out/j1/dump/lso: jump, feature ranker) and lso direction models (J1 cache).
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import g2_pixrank as G

OUT = HERE / "out" / "g3"
J1 = HERE / "out" / "j1"
ALL, RASTER = G.ALL, G.RASTER


def key(vols):
    return hashlib.md5(",".join(sorted(vols)).encode()).hexdigest()[:10]


def splits():
    return [(d, sorted(v for v in ALL if G.DAY_OF[v] != d), sorted(v for v in ALL if G.DAY_OF[v] == d)) for d in G.DAYS]


def run_train(only=None):
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [s for s in splits() if (not only or s[0] in only) and not (OUT / f"train_{s[0]}.json").exists()]
    G.log(f"{len(todo)} splits to train: {[s[0] for s in todo]}; about {len(todo) * 24} min")
    if not todo:
        return
    frames, maps = G.load_frames(ALL)
    t0 = time.time()
    for k, (day, tr, va) in enumerate(todo):
        P = G.make_pairs(tr, maps, ob=True)
        S = G.pair_summary(P)
        G.log(f"split {k + 1}/{len(todo)} lso {day}: train {len(tr)} volumes, hold out {va}; pairs {S['pairs']}")
        model, info = G.train(P, frames, G.SAMPLES, G.CAP_MIN, f"lso {day}", seed=k)
        G.tables(model, frames, maps, va, OUT / "tab", f"lso_{day}")
        torch.save(model.state_dict(), OUT / f"model_lso_{day}.pt")
        info.update(S, train_vols=tr, val=va)
        (OUT / f"train_{day}.json").write_text(json.dumps(info, indent=1))
        el = time.time() - t0
        G.log(f"split lso {day} done; {k + 1}/{len(todo)} splits, ~{el / (k + 1) * (len(todo) - k - 1) / 60:.0f} min left")
        del model
        torch.cuda.empty_cache()


def run_eval():
    G.OUT = OUT
    res, pe = {}, {}
    for k, (day, tr, va) in enumerate(splits()):
        f = OUT / f"lso_{day}.npz"
        if f.exists():
            G.log(f"lso {day}: saved, skipped"); continue
        dirm = next((p for p in (J1 / "cache" / f"dir_all_{key(tr)}.joblib", G.ROOT / "finish" / "cache" / f"dir_all_{key(tr)}.joblib") if p.exists()), None)
        if dirm is None:
            raise SystemExit(f"lso {day}: direction models dir_all_{key(tr)} not found (J1)")
        G.log(f"eval split {k + 1}/7 lso {day}")
        G.run_eval(tabdir=OUT / "tab", tag=f"lso_{day}", vols=va, dump=J1 / "dump" / "lso", dirm_path=dirm)


def report():
    G.OUT = OUT
    R, Z, pe = {}, {}, {}
    for day, tr, va in splits():
        r, z = G.load_res(f"lso_{day}")
        for rule in r:
            for B in r[rule]:
                R.setdefault(rule, {}).setdefault(B, {}).update(r[rule][B])
        for k in z.files:
            Z[k] = z[k]
        pe.update(json.loads((OUT / f"pairs_lso_{day}.json").read_text()))
    vols = sorted(R["feat"][50])
    assert len(vols) == 40
    groups = [("all 40", vols), ("raster 01-13", vols[:13]), ("outward 14-40", vols[13:]),
              ("choosing days", [v for v in vols if G.DAY_OF[v] in G.CHOOSING])]
    L = ["| rule | exact | images mean / p90 | within 1 | within 2 | @10 | @12 | @15 | @20 | @25 | "
         + " | ".join(g for g, _ in groups[1:]) + " | vs reference, all 40: points (95%) | images (95%) |",
         "|---" * 15 + "|"]
    for r in G.RULES:
        o = G.stats(R, r, vols)
        cells = [G.stats(R, r, vs) for _, vs in groups[1:]]
        if r == "feat":
            tail = "reference | |"
        else:
            d = G.boot(R[r][50], R["feat"][50], vols)
            tail = f"{d[0]:+.2f} ({d[1]:+.2f} to {d[2]:+.2f}) | {d[3]:+.2f} ({d[4]:+.2f} to {d[5]:+.2f}) |"
        L.append(f"| {G.RULE_NAME[r]} | {o['exact']:.1f}% | {o['img']:.2f} / {o['p90']:.0f} | {o['w1']:.1f}% | {o['w2']:.1f}% | "
                 + " | ".join(f"{o[f'b{B}']:.1f}%" for B in (10, 12, 15, 20, 25)) + " | "
                 + " | ".join(f"{c['exact']:.1f}% / {c['img']:.2f}" for c in cells) + f" | {tail}")
    L.append("")
    ch = groups[3][1]
    for r in ("mean", "pix"):
        d = G.boot({v: R[r][50][v] for v in ch}, {v: R["feat"][50][v] for v in ch}, ch)
        L.append(f"Choosing days, {r} minus reference: {d[0]:+.2f} points ({d[1]:+.2f} to {d[2]:+.2f}), {d[3]:+.2f} images ({d[4]:+.2f} to {d[5]:+.2f})")
    L.append("")
    L.append("| rating (all 40, lso) | pairs within 2: all | same shell | cross shell | anchor 0-1 steps | bad optima | refused moves onto optimum |")
    L.append("|---|---|---|---|---|---|---|")
    for k in ("pix", "feat", "mean", "sharp"):
        s = {g: np.sum([pe[v][k][g] for v in vols], 0) for g in ("all", "same", "cross", "l1le1")}
        extra = (f"{sum(pe[v][k]['opt_bad'] for v in vols)} of 40 | {sum(pe[v][k]['refuse'] for v in vols)} of 240" if k != "sharp" else "- | -")
        L.append(f"| {k} | " + " | ".join(f"{100 * s[g][0] / s[g][1]:.1f}%" for g in ("all", "same", "cross", "l1le1")) + f" | {extra} |")
    L.append("")
    for r in ("mean", "pix"):
        lose = sorted([(v, 100 * (R[r][50][v][:, 0].mean() - R["feat"][50][v][:, 0].mean())) for v in vols], key=lambda x: x[1])
        L.append(f"{r}: volumes losing > 10 points: {sum(x[1] < -10 for x in lose)}; losing > 5: {sum(x[1] < -5 for x in lose)}; "
                 f"gaining > 5: {sum(x[1] > 5 for x in lose)}")
        L.append("  choosing-day volumes changing by 2 points or more: " + "; ".join(
            f"{v[-2:]} {d:+.0f}" for v, d in lose if abs(d) >= 2 and G.DAY_OF[v] in G.CHOOSING))
    miss = np.sum([Z[f"pix|50|{v}|miss"] for v in vols], 0)
    L.append(f"\nPixel value missing (synthetic margin frame) in {miss[0]} of {miss[1]} rating lookups (pixel rule); feature ranker used there.")
    txt = "\n".join(L)
    (OUT / "tables.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.train:
        run_train(a.only)
    if a.eval:
        run_eval()
    if a.report or a.eval:
        report()


if __name__ == "__main__":
    main()
