"""J3 report: tables, per-rule choice on the choosing days (lso only), default and fast settings, saved arrays.

    python night2/j3_report.py            (seconds; needs night2/out/j3/parts from j3_stop.py --run)
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import j1_baseline as J1                                        # noqa: E402
import j3_stop as S                                             # noqa: E402

OUT = S.OUT
ALL, RASTER, OUTWARD, DAY_OF, CHOOSING, CV = S.ALL, S.RASTER, S.OUTWARD, S.DAY_OF, S.CHOOSING, S.CHOOSE_VOLS
RULES = {                                                        # pre-declared; rule 6 added after looking at failures
    "1 none": ["ref"],
    "2 absolute bar": ["abs02", "abs05"],
    "3 relative bar": ["rel05", "rel10", "rel20"],
    "4 min checks": ["abs05m2", "abs05m3", "rel20m3"],
    "5 focus pair first": ["fp_abs02", "fp_abs05", "fp_rel20"],
}
R6 = HERE / "out" / "j3" / "rule6.json"                         # {"name": "...", "sets": [...]} written once rule 6 is declared


def rules():
    r = dict(RULES)
    if R6.exists():
        j = json.loads(R6.read_text())
        r["6 " + j["name"]] = j["sets"]
    return r


def stats(V, BV, vols):
    A = np.vstack([V[v] for v in vols])
    fin = np.abs(A[:, 2:5]).max(1)
    o = dict(exact=100 * A[:, 0].mean(), img=A[:, 1].mean(), p90=np.percentile(A[:, 1], 90),
             w1=100 * (fin <= 1).mean(), w2=100 * (fin <= 2).mean(), o25=100 * (A[:, 1] > 25).mean())
    for B in (10, 12, 15, 20, 25):
        o[f"b{B}"] = 100 * np.concatenate([BV[B][v][:, 0] for v in vols]).mean()
    return o


HEAD = ("| setting | exact | images mean / p90 | within 1 | within 2 | @10 | @12 | @15 | @20 | @25 | raster 01-13 | outward 14-40 | "
        "choosing days | vs reference: points | images | volumes losing > 2 points |")
SEP = "|" + "---|" * 16


def row(R, Bd, sp, st, ref="ref"):
    o = stats(R[sp][st], Bd[sp][st], ALL)
    g = {k: stats(R[sp][st], Bd[sp][st], vs) for k, vs in (("r", RASTER), ("o", OUTWARD), ("c", CV))}
    if st == ref:
        d, los = "reference", ""
        dd = " | "
    else:
        b = J1.boot(R[sp][st], R[sp][ref], ALL)
        dd = f"{b[0]:+.2f} ({b[1]:+.2f} to {b[2]:+.2f}) | {b[3]:+.2f} ({b[4]:+.2f} to {b[5]:+.2f})"
        los = S.fmt_losers(S.vol_loss(R[sp][st], R[sp][ref], ALL), 2)
    return (f"| {st} | {o['exact']:.1f}% | {o['img']:.2f} / {o['p90']:.0f} | {o['w1']:.1f}% | {o['w2']:.1f}% | "
            + " | ".join(f"{o[f'b{B}']:.1f}%" for B in (10, 12, 15, 20, 25))
            + " | " + " | ".join(f"{g[k]['exact']:.1f}% / {g[k]['img']:.2f}" for k in "roc") + f" | {dd} | {los} |")


def choose(R, sets, a_choose_exact):
    """Per-rule choice on the choosing days under lso only.  default-pick: largest saving with exact down <= 0.5 points
    and no choosing-day volume down > 5; fast-pick: fewest images with exact >= v3_clean's choosing-day exact and no
    choosing-day volume down > 15."""
    ref = R["lso"]["ref"]
    e0 = np.vstack([ref[v] for v in CV])[:, 0].mean() * 100
    i0 = np.vstack([ref[v] for v in CV])[:, 1].mean()
    rows, dpick, fpick = [], None, None
    for st in sets:
        A = np.vstack([R["lso"][st][v] for v in CV])
        e, i = 100 * A[:, 0].mean(), A[:, 1].mean()
        worst = min(S.vol_loss(R["lso"][st], ref, CV).values())
        okd = e - e0 >= -0.5 and worst >= -5
        okf = e >= a_choose_exact and worst >= -15
        rows.append((st, e - e0, i - i0, worst, okd, okf))
        if okd and (dpick is None or i < dpick[1]):
            dpick = (st, i)
        if okf and (fpick is None or i < fpick[1]):
            fpick = (st, i)
    return rows, dpick and dpick[0], fpick and fpick[0]


def crit(R, st, ref="ref"):
    """All-40 checks: (lso diff, r2o diff, worst volume lso, worst r2o, lso exact, lso images, lso r2o blockers)."""
    out = {}
    for sp in ("lso", "r2o"):
        b = J1.boot(R[sp][st], R[sp][ref], ALL)
        dv = S.vol_loss(R[sp][st], R[sp][ref], ALL)
        out[sp] = dict(d=b[0], di=b[3], worst=min(dv.values()), dv=dv,
                       exact=100 * np.vstack([R[sp][st][v] for v in ALL])[:, 0].mean(),
                       img=np.vstack([R[sp][st][v] for v in ALL])[:, 1].mean())
    out["default_ok"] = all(out[sp]["d"] >= -0.5 and out[sp]["worst"] >= -5 for sp in ("lso", "r2o"))
    return out


def save_arrays(R, Bd, named):
    for sp in ("cv5", "lso", "r2o"):
        d = {}
        for lab, st in named.items():
            if st is None:
                continue
            for v in ALL:
                d[f"{lab}|50|{v}"] = R[sp][st][v]
                for B in (25, 20, 15, 12, 10):
                    d[f"{lab}|{B}|{v}"] = Bd[sp][st][B][v]
        np.savez_compressed(OUT / f"{sp}.npz", **d)


def report():
    RU = rules()
    sets = [s for v in RU.values() for s in v]
    R, Bd = S.load(sets)
    sets = [s for s in sets if all(S.complete(R, sp, s) for sp in ("cv5", "lso", "r2o"))]
    # reference = J1's B, every column
    for sp in ("cv5", "lso", "r2o"):
        z = np.load(J1.OUT / f"{sp}.npz")
        for v in ALL:
            assert np.array_equal(R[sp]["ref"][v], z[f"B|50|{v}"]), (sp, v)
            for B in (25, 20, 15, 12, 10):
                assert np.array_equal(Bd[sp]["ref"][B][v], z[f"B|{B}|{v}"]), (sp, v, B)
    print("reference equals J1's B on every episode, column and budget under cv5, lso and r2o")
    z = np.load(J1.OUT / "lso.npz")
    a_all = 100 * np.concatenate([z[f"A|50|{v}"][:, 0] for v in ALL]).mean()
    a_ch = 100 * np.concatenate([z[f"A|50|{v}"][:, 0] for v in CV]).mean()
    L = []
    for sp in ("lso", "r2o", "cv5"):
        L += [f"## {sp}", "", HEAD, SEP]
        for st in sets:
            L.append(row(R, Bd, sp, st))
        L.append("")
    L += ["`*` = scoring-day volume (named, number withheld). Budget columns are true reruns.", ""]
    # choice on choosing days
    L += ["## Choice on the choosing days, lso only (vs reference on the 25 choosing-day volumes)", "",
          f"v3_clean (lso) choosing-day exact: {a_ch:.1f}%; all 40: {a_all:.2f}%.", "",
          "| rule | setting | exact (points) | images | worst choosing-day volume (points) | default-eligible | fast-eligible |",
          "|---|---|---|---|---|---|---|"]
    picks = {}
    for rn, rs in RU.items():
        rs = [s for s in rs if s in sets]
        if rn.startswith("1"):
            continue
        rows_, dp, fp = choose(R, rs, a_ch)
        picks[rn] = (dp, fp)
        for st, de, di, w, okd, okf in rows_:
            L.append(f"| {rn} | {st} | {de:+.2f} | {di:+.2f} | {w:+.1f} | {'yes' if okd else 'no'} | {'yes' if okf else 'no'} |")
    L.append("")
    L += ["Picks per rule (default-pick / fast-pick): " + "; ".join(f"{rn}: {dp or '-'} / {fp or '-'}" for rn, (dp, fp) in picks.items()), ""]
    # all-40 test of the picks
    L += ["## All-40 test of the picks (lso and r2o vs reference)", "",
          "| setting | lso exact / images | lso points | lso worst volume | r2o exact / images | r2o points | r2o worst volume | default rule | fast rule (lso >= v3_clean, no volume < -15) |",
          "|---|---|---|---|---|---|---|---|---|"]
    cands = sorted({s for dp, fp in picks.values() for s in (dp, fp) if s})
    C = {}
    for st in cands:
        c = crit(R, st); C[st] = c
        wl = min(c["lso"]["dv"], key=c["lso"]["dv"].get); wr = min(c["r2o"]["dv"], key=c["r2o"]["dv"].get)
        nm = lambda v, d: f"{v[-2:]} {d:+.1f}" if DAY_OF[v] in CHOOSING else f"{v[-2:]}* ({'> 5' if d < -5 else '<= 5'} lost)"
        c["fast_ok"] = c["lso"]["exact"] >= a_all and c["lso"]["worst"] >= -15
        L.append(f"| {st} | {c['lso']['exact']:.2f}% / {c['lso']['img']:.2f} | {c['lso']['d']:+.2f} | {nm(wl, c['lso']['worst'])} | "
                 f"{c['r2o']['exact']:.2f}% / {c['r2o']['img']:.2f} | {c['r2o']['d']:+.2f} | {nm(wr, c['r2o']['worst'])} | "
                 f"{'PASS' if c['default_ok'] else 'fail'} | {'PASS' if c['fast_ok'] else 'fail'} |")
    dflt = min([s for s in cands if C[s]["default_ok"]], key=lambda s: C[s]["lso"]["img"], default=None)
    fast = min([s for s in cands if C[s]["fast_ok"]], key=lambda s: C[s]["lso"]["img"], default=None)
    L += ["", f"**default: {dflt or 'none qualifies'}**; **fast: {fast or 'none qualifies'}**", ""]
    # any setting at all (not only picks) that would pass the default rule on all 40
    allc = {st: crit(R, st) for st in sets if st != "ref"}
    anyd = [s for s in allc if allc[s]["default_ok"]]
    L.append("Settings passing the default rule on all 40 among ALL tried (not only picks): " + (", ".join(anyd) or "none"))
    L.append("")
    L.append("Blocking volumes for every setting (lso / r2o, volumes losing > 5 points; `*` scoring day):")
    for st, c in allc.items():
        L.append(f"- {st}: lso {S.fmt_losers(c['lso']['dv'], 5)}; r2o {S.fmt_losers(c['r2o']['dv'], 5)}; "
                 f"points lso {c['lso']['d']:+.2f}, r2o {c['r2o']['d']:+.2f}; images lso {c['lso']['di']:+.2f}, r2o {c['r2o']['di']:+.2f}")
    note = "choosing-day pick"
    if dflt is None and anyd:                                    # no pick qualifies: name the one tried setting that does
        dflt = min(anyd, key=lambda s: allc[s]["lso"]["img"]); note = "NOT a choosing-day pick (only setting passing on all 40)"
    L.append("")
    L.append(f"Named default: {dflt} ({note}); fast: {fast}")
    txt = "\n".join(L)
    (OUT / "tables.md").write_text(txt + "\n", encoding="utf-8")
    print(txt)
    named = {"ref": "ref", "default": dflt, "fast": fast, "fp_abs05": "fp_abs05", "jg20_fp_abs05": "jg20_fp_abs05"}
    save_arrays(R, Bd, {k: v for k, v in named.items() if v in sets})
    (OUT / "named.json").write_text(json.dumps({"default": dflt, "fast": fast, "default_note": note}))
    print(f"\nsaved {OUT}/{{cv5,lso,r2o}}.npz with keys <ref|default|fast>|<budget>|<vol>; default={dflt}, fast={fast}")
    return R, Bd, dflt, fast


if __name__ == "__main__":
    report()
