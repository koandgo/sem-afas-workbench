"""Their feat.py features (all 137) for every MoS2 image, centre 388-pixel crop, for running their v4 on the series.
    .venv/Scripts/python.exe local/mos2_v4_features.py   -> outputs/mos2/v4_features.npz (off, F)
Same crop as our formula jump used (fixed before any result).  Also checks that features 0-133 don't change when an image
is multiplied by a constant (so v4's 'brightness left in' and 'divided out' runs are the same)."""
import io, os, sys, zipfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "v4_run"))
import feat
OUT = os.path.join(HERE, "..", "outputs", "mos2"); SRC = os.path.join(HERE, "..", "data_mos2", "2026-12-16_MoS2_hackathon_focusstigseries")
Z = np.load(os.path.join(OUT, "scores.npz"))
F, worst = [], 0.0
for i, name in enumerate(Z["files"]):
    z = zipfile.ZipFile(os.path.join(SRC, str(name))); a = np.load(io.BytesIO(z.read("data.npy")), allow_pickle=False).astype(np.float32)[62:450, 62:450]
    f = feat.extract(a); F.append(f)
    if i % 50 == 0: worst = max(worst, float(np.abs(feat.extract(a / a.mean())[:134] - f[:134]).max()))
np.savez(os.path.join(OUT, "v4_features.npz"), off=Z["off"], F=np.array(F, np.float32))
print(len(F), "images; largest change in features 0-133 when divided by the mean:", worst)
