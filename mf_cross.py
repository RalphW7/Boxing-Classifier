"""Malachi's crosses (mf, right wrist, southpaw): tune detection and classification of southpaw_cross.

The watch is on Malachi's lead (right) hand, so a cross is thrown by the hand WITHOUT the watch. The watch only
sees the lead hand reacting (guard tightening, torso turn). On drilled data that motion is about 4x weaker than a
jab or hook (median peak activity ~5 vs ~21), so in freestyle the default detector threshold (0.4 x the
recording's strongest motion) skips nearly every cross: it finds ~198 detections for 290 true punches.

This script, for mf only:
  1. Detector sweep: tries height_frac / return_ratio / valley_ratio settings of detector v2 and reports how far
     the number of detections is from the true total INCLUDING crosses, per freestyle session.
  2. Classifier comparison, leave-one-session-out over mf's freestyle sessions:
       A. current setup: default detector, crosses ignored
       B. default detector, crosses as a class
       C. tuned detector, crosses as a class
       D. tuned detector, crosses as a class, plus log peak activity as a feature (crosses are weaker)
     Each fold trains on drilled jab/hook(/cross) windows, self-trains on the other freestyle sessions with their
     filename counts (punchclf.constrained_labels), then predicts the held-out session WITHOUT its counts.
  Every setup is scored against the full true counts, crosses included, so A shows what ignoring crosses costs.

Scores per held-out session (none predictions are not counted as punches):
  count error % = sum over classes |predicted - true| / true punches   (lower is better)
  mix match     = overlap of predicted and true class proportions (1.0 = identical), as in train_eval.py

The chosen height_frac goes in people.json ("mf": {..., "detector": {"height_frac": ...}}), which train_eval.py
and predict.py use. "default" below always means the shared DET_FREESTYLE, not mf's people.json setting.

Note: the sweep picks detector settings on the same sessions it is scored on (3 numbers fit to counts only),
so C/D are slightly optimistic. More mf freestyle sessions would fix that.

Usage:
    python mf_cross.py                              # sweep + compare A-D, writes results/mf_cross/
    python mf_cross.py --height-frac 0.12 --return-ratio 0.3 --valley-ratio 0.5   # skip picking, use these
    python mf_cross.py --seeds 5 --rounds 2
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from punchclf import (DET_FREESTYLE, DET_SINGLE, NONE, ROOT, WINDOW_HALF_S, activity, allowed_classes,
                      constrained_labels, detect, extract_features, load, predict_allowed, recordings)

PERSON = "mf"
WRIST, STANCE = "right", "southpaw"
CROSS = "southpaw_cross"
GRID = dict(height_frac=[0.08, 0.1, 0.12, 0.15, 0.2, 0.3, 0.4],
            return_ratio=[0.0, 0.3, 0.5, 0.7],
            valley_ratio=[0.5, 0.7])


def make_model(seed):
    return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1, class_weight="balanced")


def sessions(kind):
    return [dict(r, sig=load(r["path"])) for r in recordings(kind) if r["person"] == PERSON]


def windows(sig, det, strength=False):
    """Features of every detected punch in one recording (+ log peak activity if strength)."""
    t, rr, ua, g = sig
    p, fs = detect(t, rr, ua, **det)
    a = activity(rr, ua, fs, det["smooth_s"], det["acc_w"])
    rows = []
    for i in p:
        f = extract_features(t, rr, ua, g, i, fs, WINDOW_HALF_S)
        if strength:
            f["log_peak_act"] = float(np.log(max(a[i], 1e-6)))
        rows.append(f)
    return pd.DataFrame(rows)


# ---------- 1. detector sweep ----------

def sweep(frees):
    rows = []
    for hf, rr_, vr in itertools.product(*GRID.values()):
        det = dict(DET_FREESTYLE, height_frac=hf, return_ratio=rr_, valley_ratio=vr)
        err, signed, found = [], [], 0
        for s in frees:
            t, rr, ua, _ = s["sig"]
            n, tt = len(detect(t, rr, ua, **det)[0]), sum(s["counts"].values())
            err.append(abs(n - tt) / tt)
            signed.append((n - tt) / tt)
            found += n
        rows.append(dict(height_frac=hf, return_ratio=rr_, valley_ratio=vr, found=found,
                         count_err_pct=100 * np.mean(err), bias_pct=100 * np.mean(signed)))
    return pd.DataFrame(rows).sort_values(["count_err_pct", "height_frac"], ascending=[True, False])


# ---------- 2. classifier comparison ----------

def score(pred, counts, classes):
    """pred: labels of one session; counts: true counts incl. crosses."""
    tt = sum(counts.values())
    pc = {c: int((pred == c).sum()) for c in classes if c != NONE}
    tp = sum(pc.values())
    allc = sorted(set(counts) | set(pc))
    row = dict(true_total=tt, found=len(pred), pred_none=int((pred == NONE).sum()),
               count_err_pct=100 * sum(abs(pc.get(c, 0) - counts.get(c, 0)) for c in allc) / tt,
               mix=sum(min(pc.get(c, 0) / max(tp, 1), counts.get(c, 0) / tt) for c in allc))
    for c in allc:
        row[f"true_{c}"], row[f"pred_{c}"] = counts.get(c, 0), pc.get(c, 0)
    return row


def evaluate(setup, drilled, frees, det, use_cross, strength, rounds, seeds):
    classes = allowed_classes(WRIST, STANCE, include_off_hand=use_cross)
    base = pd.concat([windows(s["sig"], DET_SINGLE, strength).assign(label=s["label"])
                      for s in drilled if use_cross or s["label"] != CROSS], ignore_index=True)
    cols = [c for c in base.columns if c != "label"]
    F = {s["name"]: windows(s["sig"], det, strength) for s in frees}
    target = {s["name"]: {c: n for c, n in s["counts"].items() if use_cross or c != CROSS} for s in frees}

    rows = []
    for seed in range(seeds):
        for held in frees:
            m = make_model(seed).fit(base[cols], base.label)
            for _ in range(rounds):
                extra = []
                for s in frees:
                    f = F[s["name"]]
                    if s is held or not len(f):
                        continue
                    _, P, cls = predict_allowed(m, f[cols], classes)
                    extra.append(f[cols].assign(label=constrained_labels(P, cls, target[s["name"]])[0]))
                d = pd.concat([base, *extra], ignore_index=True)
                m = make_model(seed).fit(d[cols], d.label)
            f = F[held["name"]]
            pred = predict_allowed(m, f[cols], classes)[0] if len(f) else np.array([])
            rows.append(dict(setup=setup, seed=seed, session=held["name"], **score(pred, held["counts"], classes)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--height-frac", type=float, help="detector threshold (fraction of the recording's p99 activity)")
    ap.add_argument("--return-ratio", type=float, help="return-to-guard rule strength (0 = off)")
    ap.add_argument("--valley-ratio", type=float, help="how deep the dip between two punches must be")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=2, help="self-training rounds (0 = drilled only)")
    ap.add_argument("--top", type=int, default=10, help="sweep rows to print")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "mf_cross"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    drilled, frees = sessions("single"), sessions("freestyle")
    if not frees:
        raise SystemExit("No mf freestyle data. Run: python prepare_data.py path/to/recordings --clean")
    true_total = sum(sum(s["counts"].values()) for s in frees)
    print(f"mf: {len(drilled)} drilled sessions ({', '.join(s['label'] for s in drilled)}), "
          f"{len(frees)} freestyle sessions, {true_total} true punches incl. "
          f"{sum(s['counts'].get(CROSS, 0) for s in frees)} crosses")

    sw = sweep(frees)
    sw.round(2).to_csv(os.path.join(args.out, "detector_sweep.csv"), index=False)
    d0 = DET_FREESTYLE
    cur = sw[(sw.height_frac == d0["height_frac"]) & (sw.return_ratio == d0["return_ratio"])
             & (sw.valley_ratio == d0["valley_ratio"])]
    print(f"\n=== 1. Detector sweep: detections vs true punches incl. crosses (mean per session) ===")
    print(sw.head(args.top).round(2).to_string(index=False))
    print("current default:\n" + cur.round(2).to_string(index=False))

    best = sw.iloc[0]
    tuned = dict(DET_FREESTYLE,
                 height_frac=args.height_frac if args.height_frac is not None else float(best.height_frac),
                 return_ratio=args.return_ratio if args.return_ratio is not None else float(best.return_ratio),
                 valley_ratio=args.valley_ratio if args.valley_ratio is not None else float(best.valley_ratio))
    print(f"\nusing tuned detector: height_frac {tuned['height_frac']}, return_ratio {tuned['return_ratio']}, "
          f"valley_ratio {tuned['valley_ratio']}")

    setups = [("A default det, no crosses", DET_FREESTYLE, False, False),
              ("B default det, crosses", DET_FREESTYLE, True, False),
              ("C tuned det, crosses", tuned, True, False),
              ("D tuned det, crosses, strength", tuned, True, True)]
    rows = []
    for name, det, use_cross, strength in setups:
        rows += evaluate(name, drilled, frees, det, use_cross, strength, args.rounds, args.seeds)
        print(f"  {name:32s} done")
    res = pd.DataFrame(rows)
    order = [s[0] for s in setups]

    print(f"\n=== 2. Held-out sessions (leave-one-session-out, {args.seeds} seeds, {args.rounds} self-training rounds) ===")
    print("Scored against true counts INCLUDING crosses.")
    summ = res.groupby("setup")[["count_err_pct", "mix", "found", "pred_none"]].mean().reindex(order)
    print(summ.round(3).to_string())

    print("\nTotals over all sessions, true -> predicted (avg over seeds):")
    classes = ["southpaw_jab", "southpaw_cross", "right_hook"]
    for name in order:
        a = res[res.setup == name].groupby("session").mean(numeric_only=True).sum()
        print(f"  {name:32s} " + "  ".join(f"{c} {a.get(f'true_{c}', 0):.0f}->{a.get(f'pred_{c}', 0):.0f}"
                                           for c in classes) + f"  | none {a.pred_none:.0f}")

    main_setup = summ.count_err_pct.idxmin()
    avg = res[res.setup == main_setup].groupby("session").mean(numeric_only=True)
    show = ["true_total", "found", "pred_none"] + [f"{p}_{c}" for c in classes for p in ("true", "pred")
                                                   if f"{p}_{c}" in avg] + ["count_err_pct", "mix"]
    print(f"\n=== Per session, best setup: {main_setup} ===")
    print(avg[show].round(1).to_string())

    res.to_csv(os.path.join(args.out, "per_session_all_setups.csv"), index=False)
    summ.round(3).to_csv(os.path.join(args.out, "summary.csv"))
    print(f"\nSaved detector_sweep.csv, summary.csv and per_session_all_setups.csv to {args.out}")


if __name__ == "__main__":
    main()
