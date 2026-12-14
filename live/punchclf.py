"""Shared code: load Sensor Logger watch data, find punches, compute features."""
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

CLASSES = ["jab", "cross", "hook", "uppercut"]
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")

# Punch detector settings. Drilled sessions have ~2 s between punches; freestyle combos are much faster.
DET_SINGLE = dict(smooth_s=0.08, acc_w=4, height_frac=0.5, min_gap_s=0.8, floor=1.5)
DET_FREESTYLE = dict(smooth_s=0.08, acc_w=4, height_frac=0.4, min_gap_s=0.3, floor=1.5)
WINDOW_HALF_S = 0.25  # features use +-0.25 s around each punch

COUNT_RE = re.compile(r"(jab|cross|hook|uppercut)s?_?(\d+)", re.I)


# ---------- recordings ----------

def parse_counts(name):
    """'rw_freestyle_jabs32_hooks3_uppercuts_5' -> {'jab': 32, 'cross': 0, 'hook': 3, 'uppercut': 5}"""
    c = {k: 0 for k in CLASSES}
    for k, n in COUNT_RE.findall(name):
        c[k.lower()] += int(n)
    return c


def load(path):
    """Read WristMotion.csv from a recording folder."""
    w = pd.read_csv(os.path.join(path, "WristMotion.csv"))
    t = w.seconds_elapsed.values
    rr = w[["rotationRateX", "rotationRateY", "rotationRateZ"]].values   # rad/s
    ua = w[["accelerationX", "accelerationY", "accelerationZ"]].values   # g, gravity removed
    g = w[["gravityX", "gravityY", "gravityZ"]].values                   # g
    return t, rr, ua, g


def recordings(kind, data_dir=DATA):
    """List prepared recordings in data/single or data/freestyle."""
    out = []
    for d in sorted(glob.glob(os.path.join(data_dir, kind, "*"))):
        name = os.path.basename(d)
        out.append(dict(path=d, name=name, person=name.split("_")[0], counts=parse_counts(name)))
    return out


def single_label(name):
    c = parse_counts(name)
    return max(c, key=c.get)


# ---------- punch detection ----------

def activity(rr, ua, fs, smooth_s, acc_w):
    a = np.linalg.norm(rr, axis=1) + acc_w * np.linalg.norm(ua, axis=1)
    k = max(1, int(smooth_s * fs))
    return np.convolve(a, np.ones(k) / k, "same")


def detect(t, rr, ua, smooth_s, acc_w, height_frac, min_gap_s, floor):
    """Return sample indices of punch peaks. The threshold is relative to the recording's own
    strongest motions, so quieter wrists still get detected."""
    fs = 1.0 / np.median(np.diff(t))
    a = activity(rr, ua, fs, smooth_s, acc_w)
    h = max(floor, height_frac * np.percentile(a, 99))
    p, _ = find_peaks(a, height=h, distance=max(1, int(min_gap_s * fs)), prominence=0.5 * h)
    return p, fs


# ---------- features ----------

def _raw_features(t, rr, ua, g, idx, fs, half_s):
    h = int(half_s * fs)
    lo, hi = max(0, idx - h), min(len(t), idx + h)
    R, A, G = rr[lo:hi], ua[lo:hi], g[lo:hi]
    rm, am = np.linalg.norm(R, axis=1), np.linalg.norm(A, axis=1)
    f = {}
    for nm, s in (("gyro_mag", rm), ("acc_mag", am)):
        f[nm + "_max"] = s.max()
        f[nm + "_mean"] = s.mean()
        f[nm + "_dur"] = (s > 0.5 * s.max()).sum() / fs
        f[nm + "_argmax"] = s.argmax() / fs
    e = np.sort(np.abs(R).sum(0) / (np.abs(R).sum() + 1e-9))[::-1]
    f["gyro_share1"], f["gyro_share2"] = e[0], e[1]
    ea = np.sort(np.abs(A).sum(0) / (np.abs(A).sum() + 1e-9))[::-1]
    f["acc_share1"], f["acc_share2"] = ea[0], ea[1]
    gi, gp = G[: max(1, len(G) // 5)].mean(0), G[np.argmax(rm)]
    cos = np.dot(gi, gp) / (np.linalg.norm(gi) * np.linalg.norm(gp) + 1e-9)
    f["tilt_change"] = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    for i, ax in enumerate("xyz"):
        f[f"gyro_{ax}_max"], f[f"gyro_{ax}_min"] = R[:, i].max(), R[:, i].min()
        f[f"acc_{ax}_max"], f[f"acc_{ax}_min"] = A[:, i].max(), A[:, i].min()
        f[f"grav_{ax}_peak"] = gp[i]
    return f


def shape_features(raw):
    """Scale-free features: axis values divided by the punch's own peak, plus timing and forearm angle.
    Freestyle punches are about twice as hard as drilled ones, so raw strength misleads the model."""
    d = pd.DataFrame(index=raw.index)
    for ax in "xyz":
        for k in ("max", "min"):
            d[f"gyro_{ax}_{k}_n"] = raw[f"gyro_{ax}_{k}"] / raw.gyro_mag_max
            d[f"acc_{ax}_{k}_n"] = raw[f"acc_{ax}_{k}"] / raw.acc_mag_max
        d[f"grav_{ax}_peak"] = raw[f"grav_{ax}_peak"]
    for c in ("gyro_mag_dur", "acc_mag_dur", "gyro_mag_argmax", "acc_mag_argmax",
              "gyro_share1", "gyro_share2", "acc_share1", "acc_share2", "tilt_change"):
        d[c] = raw[c]
    d["gyro_mean_over_max"] = raw.gyro_mag_mean / raw.gyro_mag_max
    d["acc_mean_over_max"] = raw.acc_mag_mean / raw.acc_mag_max
    return d


def punch_windows(path, det):
    """Detect punches in a recording and return (features DataFrame, peak times in seconds)."""
    t, rr, ua, g = load(path)
    p, fs = detect(t, rr, ua, **det)
    raw = pd.DataFrame([_raw_features(t, rr, ua, g, i, fs, WINDOW_HALF_S) for i in p])
    feats = shape_features(raw) if len(raw) else pd.DataFrame()
    return feats, t[p] - t[0]


def load_people(path=os.path.join(ROOT, "people.json")):
    if os.path.exists(path):
        with open(path) as fh:
            return {k.lower(): v for k, v in json.load(fh).items()}
    return {}
