"""Shared code: load Sensor Logger watch data, find punches, compute features."""
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.signal import butter, find_peaks, sosfiltfilt

import detector_v2

# ---------- classes ----------
# A punch class always names the hand that threw it. The watch is on one wrist, and the sensor axes are
# mirrored between wrists, so a left hook and a right hook are different classes and are never merged.
# Filenames use plain punch words; a person's watch wrist and stance (people.json "profiles") turn each word
# into a class.
PUNCH_WORDS = ["jab", "cross", "hook", "uppercut"]
PROFILE_CLASSES = {
    # (watch wrist, stance): filename word -> class. Both profiles wear the watch on the lead hand.
    ("left", "orthodox"): {"jab": "left_jab", "hook": "left_hook", "uppercut": "left_uppercut",
                           "cross": "orthodox_cross"},
    ("right", "southpaw"): {"jab": "southpaw_jab", "hook": "right_hook", "uppercut": "right_uppercut",
                            "cross": "southpaw_cross"},
}
# Crosses come from the rear hand, which has no watch. The watch only sees the lead hand reacting, about 4x
# weaker than a jab or hook, so a person whose crosses should be found needs a lower freestyle detector
# threshold (people.json "profiles" -> "detector", see freestyle_detector). train_eval.py trains on and counts
# them by default; pass --no-use-off-hand to leave them out (include_off_hand=False here).
OFF_HAND = {"orthodox_cross", "southpaw_cross"}
NONE = "none"  # detections that are not a watch-hand punch (No_Punches sessions)
CLASSES = sorted({c for m in PROFILE_CLASSES.values() for c in m.values()}) + [NONE]

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
LABELED_WINDOWS = os.path.join(ROOT, "labeled_windows")  # <class>/<session>_wNNN.csv + index.csv

# Punch detector settings. Each config names its detector in "method" ("v1" or "v2").
# v2 (detector_v2.py: dip rule + return-to-guard rule) is the default.
# Drilled sessions keep v1 with a 0.8 s gap: no v2 setting matched it on Malachi's drilled data,
# because his drilled punches have a separate return-to-guard peak ~0.5 s later (see handoff.md section 5).
DET_V1_FREESTYLE = dict(method="v1", smooth_s=0.07, acc_w=4, height_frac=0.4, min_gap_s=0.3, floor=1.5)
DET_SINGLE = dict(method="v1", smooth_s=0.07,  # 7 samples, as tuned (see detector_v2.DET)
                  acc_w=4, height_frac=0.5, min_gap_s=0.8, floor=1.5)
DET_FREESTYLE = dict(method="v2", **detector_v2.DET)
DET_DEFAULT = DET_FREESTYLE
WINDOW_HALF_S = 0.25  # features use +-0.25 s around each punch

# Preprocessing (handoff pipeline step 1), applied by read_wrist() to every recording before detection and windows:
#   resample all columns to a uniform RESAMPLE_HZ grid (Sensor Logger runs at ~99.6-100.5 Hz with occasional gaps),
#   zero-phase low-pass LOWPASS_HZ on rotation rate, user acceleration and gravity, and trim TRIM_S from each end
#   (watch start/stop taps). Only WristMotion.csv is used, so there are no other sensors to merge.
# Set PREPROCESS = False to get the raw samples back.
PREPROCESS = True
RESAMPLE_HZ = 100.0
LOWPASS_HZ = 20.0
LOWPASS_ORDER = 4
TRIM_S = 0.5

COUNT_RE = re.compile(r"(jab|cross|hook|uppercut)s?_?(\d+)", re.I)
PEOPLE_JSON = os.path.join(ROOT, "people.json")


# ---------- people ----------

def _people_json(path=PEOPLE_JSON):
    if not os.path.exists(path):
        return {}
    with open(path) as fh:
        return json.load(fh)


def load_people(path=PEOPLE_JSON):
    """Long name -> short id, e.g. {"malachi": "mf"}."""
    d = _people_json(path)
    aliases = d.get("aliases", {} if "profiles" in d else d)
    return {k.lower(): v for k, v in aliases.items()}


def person_id(prefix):
    """Filename prefix ('malachi', 'mf', ...) -> short id."""
    return load_people().get(prefix.lower(), prefix.lower())


def profile(person):
    """Short id -> {"wrist": ..., "stance": ...} from people.json. Raises if the person isn't listed."""
    p = {k.lower(): v for k, v in _people_json().get("profiles", {}).items()}.get(person)
    if p is None:
        raise KeyError(f"{person!r} has no watch wrist / stance in people.json \"profiles\"")
    if (p["wrist"], p["stance"]) not in PROFILE_CLASSES:
        raise ValueError(f"{person!r}: no classes defined for {p['wrist']} wrist + {p['stance']} in PROFILE_CLASSES")
    return dict(wrist=p["wrist"], stance=p["stance"])


def freestyle_detector(person):
    """Freestyle detector config for this person: DET_FREESTYLE with their people.json "detector" overrides.

    e.g. "mf": {..., "detector": {"height_frac": 0.08}} lowers mf's threshold so the weak watch-hand motion of
    an off-hand cross is still detected (tuned with mf_cross.py). People without overrides get DET_FREESTYLE.
    """
    p = {k.lower(): v for k, v in _people_json().get("profiles", {}).items()}.get(person, {})
    over = p.get("detector", {})
    unknown = set(over) - set(DET_FREESTYLE)
    if unknown:
        raise ValueError(f"{person!r}: unknown detector settings {sorted(unknown)} in people.json")
    return dict(DET_FREESTYLE, **over)


def word_counts(name):
    """'rw_freestyle_jabs32_hooks3_uppercuts_5' -> {'jab': 32, 'hook': 3, 'uppercut': 5}"""
    c = {}
    for k, n in COUNT_RE.findall(name):
        c[k.lower()] = c.get(k.lower(), 0) + int(n)
    return c


def class_counts(words, wrist, stance):
    """Filename word counts -> class counts for this watch wrist and stance."""
    m = PROFILE_CLASSES[(wrist, stance)]
    return {m[w]: n for w, n in words.items()}


def allowed_classes(wrist, stance, include_off_hand=False):
    """Classes a recording from this wrist and stance can contain, none included."""
    cls = [c for c in PROFILE_CLASSES[(wrist, stance)].values() if include_off_hand or c not in OFF_HAND]
    return cls + [NONE]


def watch_counts(counts, include_off_hand=False):
    """True counts of watch-hand punches (off-hand punches dropped unless include_off_hand)."""
    return {c: n for c, n in counts.items() if include_off_hand or c not in OFF_HAND}


# ---------- recordings ----------


MOTION_COLS = ["rotationRateX", "rotationRateY", "rotationRateZ", "accelerationX", "accelerationY",
               "accelerationZ", "gravityX", "gravityY", "gravityZ"]
ANGLE_COLS = ["pitch", "roll", "yaw"]


def preprocess(w):
    """Resample to a uniform grid, low-pass the motion columns, trim the ends. Returns a new DataFrame with the
    same columns; seconds_elapsed is the new uniform time base."""
    t = w.seconds_elapsed.values
    keep = np.r_[True, np.diff(t) > 0]                       # drop repeated / out-of-order timestamps
    w, t = w[keep], t[keep]
    tn = np.arange(t[0], t[-1], 1.0 / RESAMPLE_HZ)
    out = {"seconds_elapsed": tn}
    for c in w.columns:
        if c == "seconds_elapsed" or not np.issubdtype(w[c].dtype, np.number):
            continue
        v = w[c].values.astype(float)
        if c in ANGLE_COLS:                                   # interpolate angles without jumps at +-pi
            out[c] = (np.interp(tn, t, np.unwrap(v)) + np.pi) % (2 * np.pi) - np.pi
        else:
            out[c] = np.interp(tn, t, v)
    if {"quaternionW", "quaternionX", "quaternionY", "quaternionZ"} <= out.keys():
        q = np.stack([out[k] for k in ("quaternionW", "quaternionX", "quaternionY", "quaternionZ")])
        q /= np.linalg.norm(q, axis=0)
        for k, row in zip(("quaternionW", "quaternionX", "quaternionY", "quaternionZ"), q):
            out[k] = row
    sos = butter(LOWPASS_ORDER, LOWPASS_HZ, fs=RESAMPLE_HZ, output="sos")
    for c in MOTION_COLS:
        if c in out:
            out[c] = sosfiltfilt(sos, out[c])
    if "time" in w.columns:
        out["time"] = out["time"].astype(np.int64)
    n = int(round(TRIM_S * RESAMPLE_HZ))
    df = pd.DataFrame(out)[[c for c in w.columns if c in out]]
    return df.iloc[n:len(df) - n].reset_index(drop=True)


def read_wrist(path):
    """WristMotion.csv of a recording folder, preprocessed unless PREPROCESS is False."""
    w = pd.read_csv(os.path.join(path, "WristMotion.csv"))
    return preprocess(w) if PREPROCESS else w


def load(path):
    """Read WristMotion.csv from a recording folder (preprocessed, see read_wrist)."""
    w = read_wrist(path)
    t = w.seconds_elapsed.values
    rr = w[["rotationRateX", "rotationRateY", "rotationRateZ"]].values   # rad/s
    ua = w[["accelerationX", "accelerationY", "accelerationZ"]].values   # g, gravity removed
    g = w[["gravityX", "gravityY", "gravityZ"]].values                   # g
    return t, rr, ua, g


def recordings(kind, data_dir=DATA):
    """List prepared recordings in data/single, data/freestyle or data/none.

    Each entry: path, name, kind, person, wrist, stance, label (class of a single/none session, else None),
    counts (class -> true count; off-hand classes included, see watch_counts). Read from meta.json,
    which prepare_data.py writes.
    """
    out = []
    for d in sorted(glob.glob(os.path.join(data_dir, kind, "*"))):
        meta = os.path.join(d, "meta.json")
        if not os.path.exists(meta):
            raise SystemExit(f"{d} has no meta.json. Re-run: python prepare_data.py <src> --clean")
        with open(meta) as fh:
            out.append(dict(path=d, name=os.path.basename(d), **json.load(fh)))
    return out


def predict_allowed(model, X, allowed):
    """Predict with probabilities restricted to `allowed` classes (renormalised).

    A recording only contains its own wrist's classes, so e.g. a right-wrist window can never be a left hook.
    Returns (labels, probs, classes) with probs columns in `classes` (= model.classes_) order.
    """
    cls = list(model.classes_)
    keep = np.array([c in allowed for c in cls], dtype=float)
    if not keep.any():
        raise ValueError(f"model has none of the allowed classes {allowed}")
    P = model.predict_proba(X) * keep
    s = P.sum(axis=1, keepdims=True)
    P = np.where(s > 0, P / np.where(s > 0, s, 1), keep / keep.sum())
    return np.array(cls)[P.argmax(axis=1)], P, cls


def constrained_labels(P, classes, counts):
    """Count-constrained labels for one freestyle session (handoff step 6).

    P       : (n_windows, n_classes) probabilities, columns in `classes` order (e.g. from predict_allowed)
    counts  : true count per punch class for the session, e.g. {"left_jab": 32, "left_hook": 3, ...}
    Labels are assigned so each class gets exactly its true count and the extra detections get "none",
    choosing the assignment with the highest total log-probability.
    If there are fewer detections than true punches (the detector missed some), every window gets a punch
    class and no class goes over its true count.
    Returns (labels, exact) where exact is False in that second case.
    """
    D = len(P)
    col = {c: i for i, c in enumerate(classes)}
    punches = [c for c, n in counts.items() for _ in range(n)]
    slots = np.array(punches + [NONE] * max(0, D - len(punches)), dtype=object)
    cost = {c: -np.log((P[:, col[c]] if c in col else np.zeros(D)) + 1e-9) for c in set(slots)}
    rows, cols = linear_sum_assignment(np.stack([cost[c] for c in slots], axis=1))   # D x max(D, punches)
    labels = np.empty(D, dtype=object)
    labels[rows] = slots[cols]
    return labels.astype(str), D >= len(punches)


# ---------- punch detection ----------

activity = detector_v2.activity  # |rotation rate| + acc_w * |user acceleration|, smoothed


def detect_v1(t, rr, ua, smooth_s, acc_w, height_frac, min_gap_s, floor):
    """v1 (Malachi's original): one minimum gap plus a prominence check. Return (peak indices, fs).
    The threshold is relative to the recording's own strongest motions, so quieter wrists still get detected."""
    fs = 1.0 / np.median(np.diff(t))
    a = activity(rr, ua, fs, smooth_s, acc_w)
    h = max(floor, height_frac * np.percentile(a, 99))
    p, _ = find_peaks(a, height=h, distance=max(1, int(min_gap_s * fs)), prominence=0.5 * h)
    return p, fs


DETECTORS = {"v1": detect_v1, "v2": detector_v2.detect}


def detect(t, rr, ua, method="v2", **det):
    """Return (sample indices of punch peaks, sample rate). Uses detector v2 unless method="v1".
    Pass a config dict, e.g. detect(t, rr, ua, **DET_SINGLE)."""
    if method not in DETECTORS:
        raise ValueError(f"unknown detector {method!r}, expected one of {sorted(DETECTORS)}")
    if not det and method == "v2":
        det = detector_v2.DET
    return DETECTORS[method](t, rr, ua, **det)


# ---------- features (YOUR PART) ----------

def extract_features(t, rr, ua, g, idx, fs, half_s):
    """Return a dict of features for one punch.

    idx is the sample index of the punch peak. Look at the data from idx - half_s*fs to idx + half_s*fs.
      t  : seconds, shape (n,)
      rr : rotation rate xyz in rad/s, shape (n, 3)
      ua : user acceleration xyz in g (gravity removed), shape (n, 3)
      g  : gravity vector xyz in g, shape (n, 3)
    Freestyle punches are about twice as hard as drilled ones, so these 15 features describe the punch's
    direction, not its strength (raw peak magnitudes made every hard freestyle punch look like an uppercut):
      g_start_*   : gravity direction at the window start (forearm orientation in guard)
      g_peak_*    : gravity direction at the peak
      rot_int_*   : rotation integrated over the window, rad (how far the wrist turned, per axis)
      rot_share_* : each axis's share of the peak |rotation rate| (which axis rotates most)
      acc_share_* : each axis's share of the peak |user acceleration| (which axis accelerates most)
    rot_int_* still grows with speed somewhat. Add DTW template distances here next (handoff step 4).
    """
    h = int(half_s * fs)
    lo, hi = max(0, idx - h), min(len(t), idx + h)
    R, A, G = rr[lo:hi], ua[lo:hi], g[lo:hi]
    rot = R.sum(axis=0) / fs
    rpk, apk = np.abs(R).max(axis=0), np.abs(A).max(axis=0)
    rpk, apk = rpk / max(rpk.sum(), 1e-9), apk / max(apk.sum(), 1e-9)
    f = {}
    for i, ax in enumerate("xyz"):
        f[f"g_start_{ax}"] = G[0, i]
        f[f"g_peak_{ax}"] = g[idx, i]
        f[f"rot_int_{ax}"] = rot[i]
        f[f"rot_share_{ax}"] = rpk[i]
        f[f"acc_share_{ax}"] = apk[i]
    return f


def punch_windows(path, det=DET_DEFAULT):
    """Detect punches in a recording and return (features DataFrame, peak times in seconds).
    det defaults to detector v2 (DET_FREESTYLE). Pass DET_SINGLE for drilled sessions."""
    t, rr, ua, g = load(path)
    p, fs = detect(t, rr, ua, **det)
    feats = pd.DataFrame([extract_features(t, rr, ua, g, i, fs, WINDOW_HALF_S) for i in p])
    return feats, t[p] - t[0]


# ---------- labeled windows on disk ----------

def _read_index(out_dir):
    path = os.path.join(out_dir, "index.csv")
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["file", "session"])


def _remove_files(out_dir, files):
    """Remove these files (paths relative to out_dir), then any label folder they leave empty."""
    dirs = set()
    for f in files:
        p = os.path.join(out_dir, f)
        if os.path.exists(p):
            os.remove(p)
            dirs.add(os.path.dirname(p))
    for d in dirs:
        if os.path.normpath(d) != os.path.normpath(out_dir) and os.path.isdir(d) and not os.listdir(d):
            os.rmdir(d)


def clear_windows(out_dir=LABELED_WINDOWS):
    """Delete the window CSVs listed in out_dir/index.csv, and the index itself. Other files are left alone."""
    _remove_files(out_dir, _read_index(out_dir).file)
    _remove_files(out_dir, ["index.csv"])


def save_windows(path, session, times, labels, out_dir=LABELED_WINDOWS, probs=None, classes=CLASSES,
                 info=None, window_info=None, half_s=WINDOW_HALF_S):
    """Save each punch window of one recording as its own CSV: out_dir/<label>/<session>_wNNN.csv.

    times  : peak times in seconds from the recording start, as returned by punch_windows
    labels : predicted class per window
    probs  : optional (n_windows, n_classes) probabilities, columns in `classes` order
    Each CSV holds the raw WristMotion.csv rows of the window (the same +-half_s samples the features use)
    plus session, window, label and t_from_peak (s), and the `info` fields (e.g. person, wrist, stance).
    window_info : optional {column: per-window values} added to index.csv only (e.g. the model's own label).
    out_dir/index.csv lists every saved window.
    Saving a session again replaces its earlier windows.
    """
    w = read_wrist(path)
    t = w.seconds_elapsed.values
    fs = 1.0 / np.median(np.diff(t))
    h = int(half_s * fs)
    for c in classes:
        os.makedirs(os.path.join(out_dir, c), exist_ok=True)

    index = _read_index(out_dir)
    _remove_files(out_dir, index.file[index.session == session])
    index = index[index.session != session]

    rows = []
    for i, (pt, label) in enumerate(zip(times, labels)):
        idx = int(np.argmin(np.abs((t - t[0]) - pt)))
        lo, hi = max(0, idx - h), min(len(t), idx + h)
        win = w.iloc[lo:hi].copy()
        win.insert(0, "t_from_peak", t[lo:hi] - t[idx])
        win.insert(0, "label", label)
        for k, v in reversed(list((info or {}).items())):
            win.insert(0, k, v)
        win.insert(0, "window", i)
        win.insert(0, "session", session)
        rel = os.path.join(label, f"{session}_w{i:03d}.csv")
        os.makedirs(os.path.join(out_dir, label), exist_ok=True)
        win.to_csv(os.path.join(out_dir, rel), index=False)
        row = dict(file=rel.replace(os.sep, "/"), session=session, **(info or {}), window=i, label=label,
                   peak_time_s=round(float(pt), 3), n_samples=hi - lo)
        row.update({k: v[i] for k, v in (window_info or {}).items()})
        if probs is not None:
            row.update({f"prob_{c}": round(float(p), 4) for c, p in zip(classes, probs[i])})
        rows.append(row)

    new = pd.DataFrame(rows)
    out = new if index.empty else pd.concat([index, new], ignore_index=True)
    out.to_csv(os.path.join(out_dir, "index.csv"), index=False)
    return new
