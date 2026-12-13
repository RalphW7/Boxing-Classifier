"""Random forest for Ralph's (rw, left wrist, orthodox) punches: compare feature sets with held-out self-training.

Earlier versions trained on the saved Labeled_Windows. Those labels came from one orientation-feature forest that
had seen every session and its true counts, so every feature set just learned to copy it (all scored ~0.99).
This version never uses those labels. For each feature set, labels are made inside each fold:

  1. Hold out a test set of whole freestyle sessions (default 5 of 24).
  2. Split the remaining (training) sessions into folds. For each fold, with that feature set:
       - train on Ralph's drilled windows (true labels) + no-punch windows (none),
       - self-train: label the other folds' freestyle windows so each session's counts match its filename
         (punchclf.constrained_labels), add them, retrain (--rounds times),
       - predict the held-out fold's windows WITHOUT its counts and compare the predicted counts with its filename.
  3. Refit the chosen feature set (--feature-set, default orientation) the same way on all training sessions
     and score the test sessions. The comparison above is printed for reference only.
No held-out session's windows or counts are ever used to train the model that scores it.

Scores (per session, against the filename's true counts; none predictions are not counted as punches):
  count error % = sum over classes |predicted - true| / true punches   (main score, lower is better)
  mix match     = overlap of predicted and true class proportions (1.0 = identical), as in train_eval.py
Detector misses also show up in count error, equally for every feature set.

Usage:
    python ralph_rf.py                      # 5 folds, 2 self-training rounds, writes results/ralph_rf/
    python ralph_rf.py --rounds 0           # no self-training (drilled + none only)
    python ralph_rf.py --feature-set best   # use whichever set scored best in the comparison
    python ralph_rf.py --test-frac 0.2 --folds 5 --seed 0
"""
import argparse
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from punchclf import (DET_DEFAULT, DET_FREESTYLE, DET_SINGLE, NONE, OFF_HAND, ROOT, WINDOW_HALF_S,
                      allowed_classes, constrained_labels, detect, predict_allowed, recordings, watch_counts)

PERSON = "rw"
WRIST, STANCE = "left", "orthodox"
ROT = ["rotationRateX", "rotationRateY", "rotationRateZ"]
ACC = ["accelerationX", "accelerationY", "accelerationZ"]
GRAV = ["gravityX", "gravityY", "gravityZ"]
SHAPE_POINTS = 10


# ---------- windows from the raw recordings ----------

def windows(path, det):
    """Detect punches and cut the same +-WINDOW_HALF_S windows train_eval.py uses, as DataFrames."""
    w = pd.read_csv(os.path.join(path, "WristMotion.csv"))
    t = w.seconds_elapsed.values
    p, fs = detect(t, w[ROT].values, w[ACC].values, **det)
    h = int(WINDOW_HALF_S * fs)
    out = []
    for idx in p:
        lo, hi = max(0, idx - h), min(len(t), idx + h)
        out.append(w.iloc[lo:hi].assign(t_from_peak=t[lo:hi] - t[idx]).reset_index(drop=True))
    return out


# ---------- feature sets (one window in, dict out) ----------

def _arrays(w):
    k = int(np.argmin(np.abs(w.t_from_peak.values)))          # peak row
    fs = 1.0 / np.median(np.diff(w.seconds_elapsed.values))
    return w[ROT].values, w[ACC].values, w[GRAV].values, k, fs


def feat_orientation(w):
    """15 strength-independent features (same as punchclf.extract_features): forearm orientation in guard
    and at the peak, rotation integrated per axis, and each axis's share of peak rotation / acceleration."""
    R, A, G, k, fs = _arrays(w)
    rot = R.sum(axis=0) / fs
    rpk, apk = np.abs(R).max(axis=0), np.abs(A).max(axis=0)
    rpk, apk = rpk / max(rpk.sum(), 1e-9), apk / max(apk.sum(), 1e-9)
    f = {}
    for i, ax in enumerate("xyz"):
        f[f"g_start_{ax}"], f[f"g_peak_{ax}"] = G[0, i], G[k, i]
        f[f"rot_int_{ax}"], f[f"rot_share_{ax}"], f[f"acc_share_{ax}"] = rot[i], rpk[i], apk[i]
    return f


def feat_stats(w):
    """Per-axis mean / std / min / max of rotation rate and acceleration, plus peak magnitudes.
    These depend on punch strength."""
    R, A, _, _, _ = _arrays(w)
    f = {}
    for name, X in (("rot", R), ("acc", A)):
        for i, ax in enumerate("xyz"):
            x = X[:, i]
            f.update({f"{name}_{ax}_mean": x.mean(), f"{name}_{ax}_std": x.std(),
                      f"{name}_{ax}_min": x.min(), f"{name}_{ax}_max": x.max()})
        f[f"{name}_mag_max"] = np.linalg.norm(X, axis=1).max()
    return f


def _angle_diff(a, b):
    return (b - a + np.pi) % (2 * np.pi) - np.pi


def feat_attitude(w):
    """Watch attitude: pitch and roll at start / peak / end, and pitch / roll / yaw change start->peak and
    peak->end (yaw only as a change: its absolute value is the compass heading)."""
    k = int(np.argmin(np.abs(w.t_from_peak.values)))
    f = {}
    for a in ("pitch", "roll", "yaw"):
        v = w[a].values
        if a != "yaw":
            f[f"{a}_start"], f[f"{a}_peak"], f[f"{a}_end"] = v[0], v[k], v[-1]
        f[f"{a}_d_rise"], f[f"{a}_d_fall"] = _angle_diff(v[0], v[k]), _angle_diff(v[k], v[-1])
    return f


def feat_shape(w):
    """Normalised waveform: each rotation / acceleration axis resampled to SHAPE_POINTS points and divided by
    the window's peak magnitude, so it keeps the shape and timing but not the strength."""
    R, A, _, _, _ = _arrays(w)
    x_new = np.linspace(0, 1, SHAPE_POINTS)
    x_old = np.linspace(0, 1, len(R))
    f = {}
    for name, X in (("rot", R), ("acc", A)):
        scale = max(np.linalg.norm(X, axis=1).max(), 1e-9)
        for i, ax in enumerate("xyz"):
            for j, v in enumerate(np.interp(x_new, x_old, X[:, i] / scale)):
                f[f"{name}_{ax}_s{j}"] = v
    return f


FEATURE_SETS = {
    "orientation": [feat_orientation],
    "stats": [feat_stats],
    "attitude": [feat_attitude],
    "shape": [feat_shape],
    "orientation+attitude": [feat_orientation, feat_attitude],
    "orientation+attitude+shape": [feat_orientation, feat_attitude, feat_shape],
    "all": [feat_orientation, feat_stats, feat_attitude, feat_shape],
}


def build(wins, funcs):
    rows = []
    for w in wins:
        d = {}
        for fn in funcs:
            d.update(fn(w))
        rows.append(d)
    return pd.DataFrame(rows)


# ---------- model ----------

def make_model(seed):
    return RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=-1)


ALLOWED = allowed_classes(WRIST, STANCE)                       # left_jab, left_hook, left_uppercut, none
PUNCHES = [c for c in ALLOWED if c != NONE]


def self_train(base, sessions, X, rounds, seed):
    """base: (features, labels) of drilled + none windows. sessions: names whose counts may be used."""
    Xb, yb = base
    m = make_model(seed).fit(Xb, yb)
    for _ in range(rounds):
        xs, ys = [Xb], [yb]
        for s in sessions:
            Xs, counts = X[s]
            if len(Xs):
                _, P, cls = predict_allowed(m, Xs, ALLOWED)
                xs.append(Xs)
                ys.append(constrained_labels(P, cls, counts)[0])
        m = make_model(seed).fit(pd.concat(xs, ignore_index=True), np.concatenate(ys))
    return m


def score(m, s, X):
    """Predict one held-out session without its counts; compare with the filename counts."""
    Xs, counts = X[s]
    pred = predict_allowed(m, Xs, ALLOWED)[0] if len(Xs) else np.array([])
    tt, tp = sum(counts.values()), int((pred != NONE).sum())
    row = dict(session=s, true_total=tt, detected=len(pred), pred_none=len(pred) - tp,
               count_err_pct=100 * sum(abs(int((pred == c).sum()) - counts.get(c, 0)) for c in PUNCHES) / max(tt, 1),
               mix=sum(min((pred == c).sum() / max(tp, 1), counts.get(c, 0) / max(tt, 1)) for c in PUNCHES))
    for c in PUNCHES:
        row[f"true_{c}"], row[f"pred_{c}"] = counts.get(c, 0), int((pred == c).sum())
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "ralph_rf"))
    ap.add_argument("--test-frac", type=float, default=0.2, help="share of freestyle sessions held out for test")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=2, help="self-training rounds (0 = drilled + none only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--feature-set", default="orientation", choices=list(FEATURE_SETS) + ["best"],
                    help="feature set for the test evaluation and saved model (default orientation)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    mine = lambda kind: [r for r in recordings(kind) if r["person"] == PERSON]
    drilled = [(r["label"], windows(r["path"], DET_SINGLE)) for r in mine("single") if r["label"] not in OFF_HAND]
    noise = [(NONE, windows(r["path"], DET_DEFAULT)) for r in mine("none")]
    free = {r["name"]: (windows(r["path"], DET_FREESTYLE), watch_counts(r["counts"])) for r in mine("freestyle")}
    if not free:
        raise SystemExit("No data. Run: python prepare_data.py path/to/recordings --clean")
    base_wins = [w for _, ws in drilled + noise for w in ws]
    base_y = np.array([lab for lab, ws in drilled + noise for _ in ws])
    print(f"Ralph: {len(base_wins)} drilled + none windows {pd.Series(base_y).value_counts().to_dict()}, "
          f"{sum(len(w) for w, _ in free.values())} freestyle windows in {len(free)} sessions")

    names = sorted(free)
    order = np.random.default_rng(args.seed).permutation(names)
    n_test = max(1, int(round(args.test_frac * len(names))))
    test_s, train_s = sorted(order[:n_test]), sorted(order[n_test:])
    folds = [list(train_s[k::args.folds]) for k in range(args.folds)]
    print(f"test sessions: {len(test_s)} | training sessions: {len(train_s)} in {args.folds} folds | "
          f"self-training rounds: {args.rounds}")

    rows, X_all = [], {}
    for name, funcs in FEATURE_SETS.items():
        base = (build(base_wins, funcs), base_y)
        X = {s: (build(w, funcs), c) for s, (w, c) in free.items()}
        X_all[name] = (base, X)
        for k, held in enumerate(folds):
            m = self_train(base, [s for s in train_s if s not in held], X, args.rounds, args.seed)
            rows += [dict(feature_set=name, fold=k, n_features=base[0].shape[1], **score(m, s, X)) for s in held]
        print(f"  {name:28s} done")
    cv = pd.DataFrame(rows)
    summary = (cv.groupby("feature_set")
               .agg(n_features=("n_features", "first"), count_err_pct=("count_err_pct", "mean"),
                    count_err_sd=("count_err_pct", "std"), mix=("mix", "mean"), pred_none=("pred_none", "sum"))
               .sort_values("count_err_pct"))
    print(f"\n=== Held-out cross-validation on {len(train_s)} training sessions (mean per session) ===")
    print(summary.round(3).to_string())
    print("count error includes the detector's misses: "
          f"{sum(max(0, sum(free[s][1].values()) - len(free[s][0])) for s in train_s)} punches never detected")
    cv.to_csv(os.path.join(args.out, "cv_sessions.csv"), index=False)
    summary.round(4).to_csv(os.path.join(args.out, "cv_summary.csv"))

    best = summary.index[0] if args.feature_set == "best" else args.feature_set
    base, X = X_all[best]
    m = self_train(base, train_s, X, args.rounds, args.seed)
    test = pd.DataFrame([score(m, s, X) for s in test_s]).set_index("session")
    print(f"\n=== Test sessions, feature set: {best} (model never saw these windows or counts) ===")
    show = ["true_total", "detected", "pred_none"] + [f"{p}_{c}" for c in PUNCHES for p in ("true", "pred")] \
        + ["count_err_pct", "mix"]
    print(test[show].round(2).to_string())
    print(f"mean count error {test.count_err_pct.mean():.1f}% | mean mix match {test.mix.mean():.3f}")
    test.to_csv(os.path.join(args.out, "test_sessions.csv"))

    imp = pd.Series(m.feature_importances_, index=base[0].columns).sort_values(ascending=False)
    print("\nTop 10 features:", ", ".join(f"{k} {v:.3f}" for k, v in imp.head(10).items()))
    imp.to_csv(os.path.join(args.out, "feature_importance.csv"), header=["importance"])

    final = self_train(base, names, X, args.rounds, args.seed)       # all of Ralph's sessions, for use later
    joblib.dump(dict(model=final, feature_set=best, columns=list(base[0].columns), classes=list(final.classes_)),
                os.path.join(args.out, "ralph_rf.joblib"))
    with open(os.path.join(args.out, "split.txt"), "w") as fh:
        fh.write("test sessions:\n" + "\n".join(test_s) + "\n\ntraining sessions by fold:\n"
                 + "\n".join(f"fold {k}: " + ", ".join(f) for k, f in enumerate(folds)))
    print(f"\nSaved results, feature importances, split and model to {args.out}")


if __name__ == "__main__":
    main()
