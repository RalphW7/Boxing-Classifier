"""Train on drilled single-punch sessions (+ no-punch sessions as "none"), then score every freestyle session.

Classes name the hand that threw the punch (left_jab, right_hook, ...; see punchclf.PROFILE_CLASSES), so
people with the watch on different wrists never share a class. A freestyle window can only get its own
wrist's classes or none (punchclf.predict_allowed).

Freestyle filenames only give totals, so the score compares predicted vs true punch counts:
  mix match = how much the predicted punch mix overlaps the true mix (1.0 = identical).
Off-hand punches (crosses: the rear hand has no watch) are trained on and counted by default; --no-use-off-hand
leaves them out. Freestyle detection uses each person's detector settings (punchclf.freestyle_detector).

Self-training (handoff step 6, --self-train N rounds, default 2): label each freestyle session's windows so the
counts match its filename exactly (punchclf.constrained_labels; extra detections become none), add those windows
to training, retrain, repeat. It is scored on held-out sessions only: freestyle sessions are split into folds, and
each fold is predicted by a model self-trained on the other folds. "drilled only" is the score without step 6.

Usage:
    python train_eval.py                 # 5 seeds, prints results, writes results/ and labeled_windows/
    python train_eval.py --self-train 0  # no self-training (drilled + none only)
    python train_eval.py --seeds 10
    python train_eval.py --windows-out "../../Labeled_Windows"   # where labeled windows go
    python train_eval.py --no-windows                            # skip saving windows

After training, every detected freestyle punch window is saved with its count-constrained label as
<windows-out>/<label>/<session>_wNNN.csv, plus <windows-out>/index.csv (see punchclf.save_windows). The index
also has model_label (the final model's own masked argmax) and label_source per session.
"""
import argparse
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from punchclf import (DET_SINGLE, LABELED_WINDOWS, NONE, OFF_HAND, PROFILE_CLASSES,
                      ROOT, allowed_classes, clear_windows, freestyle_detector, constrained_labels, predict_allowed, punch_windows, recordings,
                      save_windows, watch_counts)


def make_model(seed):
    # Baseline model. Try others (SVM, kNN, gradient boosting, ...) or tune this one.
    return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1, class_weight="balanced")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--windows-out", default=LABELED_WINDOWS, help="folder for labeled freestyle windows")
    ap.add_argument("--no-windows", action="store_true", help="don't save labeled freestyle windows")
    ap.add_argument("--self-train", type=int, default=2, help="rounds of count-constrained self-training (0 = off)")
    ap.add_argument("--folds", type=int, default=5, help="freestyle session folds for scoring self-training")
    ap.add_argument("--use-off-hand", action=argparse.BooleanOptionalAction, default=True,
                    help=f"train on and count off-hand classes ({', '.join(sorted(OFF_HAND))})")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    off = args.use_off_hand

    singles, frees, nones = recordings("single"), recordings("freestyle"), recordings("none")
    if not singles:
        raise SystemExit("No data. Run: python prepare_data.py path/to/recordings --clean")

    parts = []
    for r in singles:
        if r["label"] in OFF_HAND and not off:
            print(f"skip   {r['name']:45s} off-hand class {r['label']} (use --use-off-hand to include)")
            continue
        f, _ = punch_windows(r["path"], DET_SINGLE)
        f["label"], f["person"] = r["label"], r["person"]
        parts.append(f)
        print(f"train  {r['name']:45s} {len(f):3d} punches found (name says {sum(r['counts'].values())})")
    for r in nones:
        f, _ = punch_windows(r["path"], freestyle_detector(r["person"]))
        f["label"], f["person"] = NONE, r["person"]
        parts.append(f)
        print(f"train  {r['name']:45s} {len(f):3d} detections -> {NONE}")
    train = pd.concat(parts, ignore_index=True)
    cols = [c for c in train.columns if c not in ("label", "person")]
    print("\ntraining windows per class:", train.label.value_counts().to_dict())

    free = {r["name"]: (r, *punch_windows(r["path"], freestyle_detector(r["person"]))) for r in frees}  # (rec, feats, times)
    punch_classes = sorted({c for r in frees for c in allowed_classes(r["wrist"], r["stance"], off)} - {NONE})
    base = train[cols + ["label"]]

    def session_probs(m, r, f):
        return predict_allowed(m, f[cols], allowed_classes(r["wrist"], r["stance"], off))

    def self_train(names, seed):
        """Train on drilled + none, then args.self_train rounds of count-constrained freestyle labels."""
        m = make_model(seed).fit(base[cols], base.label)
        for _ in range(args.self_train):
            extra = []
            for n in names:
                r, f, _ = free[n]
                if len(f):
                    _, P, cls = session_probs(m, r, f)
                    extra.append(f[cols].assign(label=constrained_labels(P, cls, watch_counts(r["counts"], off))[0]))
            d = pd.concat([base, *extra], ignore_index=True)
            m = make_model(seed).fit(d[cols], d.label)
        return m

    def score(method, seed, name, pred):
        r = free[name][0]
        allowed = allowed_classes(r["wrist"], r["stance"], off)
        tc = watch_counts(r["counts"], off)
        tt, found = sum(tc.values()), len(pred)
        tp = int((pred != NONE).sum())
        row = dict(method=method, seed=seed, session=name, person=r["person"], true_total=tt, found=found,
                   pred_punches=tp, pred_none=found - tp,
                   mix=sum(min((pred == c).sum() / max(tp, 1), tc.get(c, 0) / max(tt, 1))
                           for c in allowed if c != NONE))
        for c in punch_classes:
            row[f"true_{c}"], row[f"pred_{c}"] = tc.get(c, 0), int((pred == c).sum())
        return row

    names = sorted(free)
    methods = ["drilled only"] + ([f"self-train x{args.self_train}"] if args.self_train else [])
    rows = []
    for seed in range(args.seeds):
        m = make_model(seed).fit(base[cols], base.label)
        for n in names:
            r, f, _ = free[n]
            rows.append(score(methods[0], seed, n, session_probs(m, r, f)[0] if len(f) else np.array([])))
        if args.self_train:
            order = np.random.default_rng(seed).permutation(names)
            for k in range(args.folds):
                held = list(order[k::args.folds])
                m = self_train([n for n in names if n not in held], seed)
                for n in held:
                    r, f, _ = free[n]
                    rows.append(score(methods[1], seed, n, session_probs(m, r, f)[0] if len(f) else np.array([])))
    res = pd.DataFrame(rows)

    base_mix = {}
    for p in sorted({r["person"] for r in frees}):
        rs = [r for r in frees if r["person"] == p]
        jab = PROFILE_CLASSES[(rs[0]["wrist"], rs[0]["stance"])]["jab"]
        base_mix[p] = round(float(np.mean([watch_counts(r["counts"], off).get(jab, 0)
                                           / sum(watch_counts(r["counts"], off).values()) for r in rs])), 3)
    print(f"\n=== Freestyle mix match per person, mean of {args.seeds} runs, held-out sessions (1.0 = perfect) ===")
    print(res.groupby(["method", "person"]).mix.mean().unstack().reindex(methods).round(3).to_string())
    print('baseline "always guess the jab class":', base_mix)

    main_method = methods[-1]
    print("\n=== Totals per person, held-out sessions (avg over runs) ===")
    for method in methods:
        avg = res[res.method == method].groupby("session").mean(numeric_only=True)
        who = res[res.method == method].groupby("session").person.first()
        for p in sorted(who.unique()):
            a = avg[who == p]
            r0 = next(r for r in frees if r["person"] == p)
            mine = [c for c in allowed_classes(r0["wrist"], r0["stance"], off) if c != NONE and f"true_{c}" in a
                    and a[[f"true_{c}", f"pred_{c}"]].values.any()]
            print(f"{method:14s} {p}: "
                  + "  ".join(f"{c} {int(a[f'true_{c}'].sum())}->{a[f'pred_{c}'].sum():.0f}" for c in mine)
                  + f"  | {NONE} {a.pred_none.sum():.0f} | detected {a.found.sum():.0f} for {int(a.true_total.sum())} true")

    avg = res[res.method == main_method].groupby("session").mean(numeric_only=True)
    used = [c for c in punch_classes if avg[[f"true_{c}", f"pred_{c}"]].values.any()]
    show = ["true_total", "found", "pred_none"] + [f"{p}_{c}" for c in used for p in ("true", "pred")] + ["mix"]
    print(f"\n=== Per session, {main_method} (avg over runs) ===")
    print(avg[show].round(1).to_string())
    avg[show].round(2).to_csv(os.path.join(args.out, "freestyle_results.csv"))

    # Cross-person checks need two people with the same watch wrist and stance (no classes are shared
    # otherwise). Add leave-one-user-out here once a third person records.

    final = self_train(names, 0)   # self-trained on every freestyle session
    joblib.dump(dict(model=final, cols=cols, use_off_hand=off), os.path.join(args.out, "model.joblib"))
    print(f"\nSaved model to {args.out}/model.joblib and per-session results to {args.out}/freestyle_results.csv")

    if not args.no_windows:
        clear_windows(args.windows_out)
        n_saved, relaxed = 0, []
        for name in names:
            r, f, times = free[name]
            if not len(f):
                continue
            own, P, cls = session_probs(final, r, f)
            labels, exact = constrained_labels(P, cls, watch_counts(r["counts"], off))
            if not exact:
                relaxed.append(name)
            n_saved += len(save_windows(
                r["path"], name, times, labels, args.windows_out, probs=P, classes=cls,
                info=dict(person=r["person"], wrist=r["wrist"], stance=r["stance"],
                          label_source="count_constrained" if exact else "count_constrained_short"),
                window_info=dict(model_label=own)))
        print(f"Saved {n_saved} labeled freestyle windows to {args.windows_out}/<label>/ (list: index.csv)")
        if relaxed:
            print(f"{len(relaxed)} sessions had fewer detections than true punches; every window there got a punch "
                  f"label and no class went over its count (label_source=count_constrained_short)")

if __name__ == "__main__":
    main()
