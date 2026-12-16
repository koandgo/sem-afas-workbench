"""Write RESULTS_BY_VOLUME.md from the saved episode arrays in out/ (no training; a few seconds)."""
import numpy as np
import nlib as L
from nlib import env

z22, z01 = np.load(L.OUT / "j22_final" / "R.npz"), np.load(L.OUT / "j01_clean" / "R.npz")
fold = {v: n for n, tr, va in L.splits("cv5") for v in va}
COLS = [("Existing v2_stencil, 5 folds", z01, "legacy__{v}"), ("Existing v2_stencil, days held out", z01, "lso_legacy__{v}"),
        ("New, no stencil, 5 folds", z22, "cross2|b|cv5|50__{v}"), ("New, no stencil, days held out", z22, "cross2|b|lso|50__{v}"),
        ("New, with stencil, 5 folds", z22, "cross2|d|cv5|50__{v}"), ("New, with stencil, days held out", z22, "cross2|d|lso|50__{v}")]
cell = lambda R: f"{100 * (R[:, 0] == 0).mean():.0f}% / {R[:, 1].mean():.1f}"
rows = []
for i, v in enumerate(env.ALL_VOLS):
    t = env.table(v)
    rows.append([v, L.DATE_OF[v], fold[v], "raster" if i < 13 else "shell", int(t.half[0]), len(t.starts())] + [cell(z[k.format(v=v)]) for _, z, k in COLS])
    print(f"[volume table] {i + 1}/40 {v}", flush=True)
for lab, vs in (("All 40 (episode-weighted)", env.ALL_VOLS), ("Without vol_14, vol_16, vol_17", [v for v in env.ALL_VOLS if v not in ("vol_14", "vol_16", "vol_17")]),
                ("Raster-ordered (vol_01 to vol_13)", env.ALL_VOLS[:13]), ("Shell-ordered (vol_14 to vol_40)", env.ALL_VOLS[13:])):
    rows.append([f"**{lab}**", "", "", "", "", sum(len(z22[f'cross2|b|cv5|50__{v}']) for v in vs)] + [cell(np.vstack([z[k.format(v=v)] for v in vs])) for _, z, k in COLS])
txt = ("# Results by volume\n\nExact success / mean steps, every start, 50-step budget. Made by `make_volume_table.py` from the saved episodes in `out/`.\n\n"
       "- **Existing v2_stencil**: the controller already in this repo (uses brightness and context features).\n"
       "- **New, no stencil**: difference-only jump, then six-neighbour ring that moves only if the neighbour is sharper AND the order-blind ranker agrees.\n"
       "- **New, with stencil**: the same plus the stencil second opinion (provisional, see `README.md`).\n"
       "- **Days held out**: no volume from the test volume's acquisition day was used in training.\n"
       "- Half-width: recorded lattice extends this many steps each side of the optimum. Order: how the volume was recorded (see `QUIRKS.md`).\n\n")
txt += L.md_table(["Volume", "Day", "Fold", "Order", "Half-width", "Episodes"] + [c[0] for c in COLS], rows)
(L.HERE / "RESULTS_BY_VOLUME.md").write_text(txt + "\n", encoding="utf-8") if hasattr(L, "HERE") else open("RESULTS_BY_VOLUME.md", "w", encoding="utf-8").write(txt + "\n")
