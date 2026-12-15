"""Per-image spectrum features shared by the offline table and the online controller.

extract(img) -> float32 vector of length NFEAT.  Layout (see SL):
  radial  20  log(ring power / noise), log-spaced rings 0.008..0.5 cycles/px
  polar   96  log(sector power / noise), 12 log-spaced rings x 8 angle sectors over [0, pi)
  harm    16  second angular harmonic of noise-subtracted power in 8 bands: (cos2t, sin2t) x 8  -> the "ellipse"
  scalar   5  kc (cutoff, cycles/px), log normalised variance, mean/255, log(noise/total power), log total power
The differences of the log features between two images of the same area cancel the specimen.
"""
import numpy as np
from scipy import fft as sfft

N = 388
_w = np.hanning(N).astype(np.float32)
WIN = np.outer(_w, _w)
_f = np.fft.fftfreq(N)
KX, KY = np.meshgrid(_f, _f)
KR = np.hypot(KX, KY)
TH = np.mod(np.arctan2(KY, KX), np.pi)
CORNER = (np.abs(KX) > 0.42) & (np.abs(KY) > 0.42)


def _labels(edges):
    lab = np.searchsorted(edges, KR.ravel(), side="right") - 1
    lab[(lab < 0) | (lab >= len(edges) - 1)] = len(edges) - 1          # overflow bin
    return lab


R_EDGES = np.geomspace(0.008, 0.5, 21)
R_LAB = _labels(R_EDGES)
P_EDGES = np.geomspace(0.01, 0.5, 13)
_pl = _labels(P_EDGES)
_al = np.minimum((TH.ravel() / np.pi * 8).astype(int), 7)
P_LAB = np.where(_pl < 12, _pl * 8 + _al, 96)
H_EDGES = np.geomspace(0.012, 0.5, 9)
H_LAB = _labels(H_EDGES)
C2, S2 = np.cos(2 * TH).ravel(), np.sin(2 * TH).ravel()
K_EDGES = np.linspace(0.01, 0.5, 61)
K_LAB = _labels(K_EDGES)
K_CNT = np.maximum(np.bincount(K_LAB, minlength=61)[:60], 1)
R_CNT = np.maximum(np.bincount(R_LAB, minlength=21)[:20], 1)
P_CNT = np.maximum(np.bincount(P_LAB, minlength=97)[:96], 1)
H_CNT = np.maximum(np.bincount(H_LAB, minlength=9)[:8], 1)

SL = {"radial": slice(0, 20), "polar": slice(20, 116), "harm": slice(116, 132), "scalar": slice(132, 137)}
NFEAT = 137
LOGDIFF = np.r_[0:116]            # features whose pairwise differences cancel the specimen


def extract(img):
    a = np.asarray(img, dtype=np.float32)
    m, sd = float(a.mean()), float(a.std())
    P = np.abs(sfft.fft2((a - m) * WIN)) ** 2
    n = float(P[CORNER].mean()) + 1e-9
    p = P.ravel()
    out = np.empty(NFEAT, np.float32)
    out[SL["radial"]] = np.log(np.bincount(R_LAB, weights=p, minlength=21)[:20] / R_CNT / n + 1e-6)
    out[SL["polar"]] = np.log(np.bincount(P_LAB, weights=p, minlength=97)[:96] / P_CNT / n + 1e-6)
    s = p - n
    den = np.maximum(np.bincount(H_LAB, weights=s, minlength=9)[:8], 0.05 * n * H_CNT)
    out[116:132:2] = np.bincount(H_LAB, weights=s * C2, minlength=9)[:8] / den
    out[117:132:2] = np.bincount(H_LAB, weights=s * S2, minlength=9)[:8] / den
    snr = np.bincount(K_LAB, weights=p, minlength=61)[:60] / K_CNT / n - 1.0
    low = np.where(snr < 1.0)[0]
    kc = K_EDGES[low[0]] if len(low) else 0.5
    tot = float(p.sum()) + 1e-9
    out[SL["scalar"]] = [kc, np.log(sd * sd / (m * m + 1e-9) + 1e-12), m / 255.0, np.log(n * p.size / tot), np.log(tot)]
    return out
