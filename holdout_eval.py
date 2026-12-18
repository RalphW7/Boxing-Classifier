"""Fixed held-out test: keep some freestyle recordings per person out of training entirely, retrain, then test.

Unlike train_eval.py's rotating folds, the test sessions here are chosen once and never touch the model:
not as training windows, not as self-training pseudo-labels, not through their filename counts.

Training set:
  - every drilled session (true labels from the folder / filename; one per class, so none can be held out)
  - every no-punch session (none)
  - the remaining freestyle sessions, with count-constrained self-training (--rounds, as in train_eval.py)
Test set:
  - --rw-test of Ralph's and --mf-test of Malachi's freestyle sessions (random with --seed, or --test names)
  - predicted WITHOUT their counts; predicted counts per punch type are compared with the filename counts

Each model seed (--seeds) trains its own forest; reported counts are the mean over seeds.
Caveat: detector settings (incl. mf's height_frac in people.json) were tuned on all sessions, test ones included.

Usage:
    python holdout_eval.py                          # 5 Ralph + 2 Malachi test sessions, 5 seeds
    python holdout_eval.py --rw-test 6 --mf-test 3 --seed 1
    python holdout_eval.py --test rw_jab74_hook8_uppercut11_2026-12-11_17-16-37 mf_cross6_jab0_hook12_2026-12-12_15-39-40
"""
import argparse
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from punchclf import (DET_SINGLE, NONE, OFF_HAND, ROOT, allowed_classes, constrained_labels, freestyle_detector,
                      predict_allowed, punch_windows, recordings, watch_counts)


def make_model(seed):
    return RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1, class_weight="balanced")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rw-test", type=int, default=5, help="Ralph freestyle sessions held out")
    ap.add_argument("--mf-test", type=int, default=2, help="Malachi freestyle sessions held out")
    ap.add_argument("--test", nargs="*", help="exact session names to hold out (overrides --rw-test/--mf-test)")
    ap.add_argument("--seed", type=int, default=0, help="seed for picking test sessions")
    ap.add_argument("--seeds", type=int, default=5, help="model seeds to average")
    ap.add_argument("--rounds", type=int, default=2, help="self-training rounds (0 = off)")
    ap.add_argument("--no-use-off-hand", dest="off", action="store_false", help="leave crosses out")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "holdout"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    off = args.off

    frees = {r["name"]: r for r in recordings("freestyle")}
    if args.test:
        test = sorted(args.test)
        missing = set(test) - set(frees)
        if missing:
            raise SystemExit(f"unknown sessions: {sorted(missing)}")
    else:
        rng = np.random.default_rng(args.seed)
        test = []
        for person, n in (("rw", args.rw_test), ("mf", args.mf_test)):
            mine = sorted(s for s, r in frees.items() if r["person"] == person)
            test += sorted(rng.permutation(mine)[:n])
    train_free = sorted(set(frees) - set(test))

    # ---- windows and features ----
    parts = []
    for r in recordings("single"):
        if r["label"] in OFF_HAND and not off:
            continue
        parts.append(punch_windows(r["path"], DET_SINGLE)[0].assign(label=r["label"]))
    for r in recordings("none"):
        parts.append(punch_windows(r["path"], freestyle_detector(r["person"]))[0].assign(label=NONE))
    base = pd.concat(parts, ignore_index=True)
    cols = [c for c in base.columns if c != "label"]
    trained = set(base.label)
    feats = {s: punch_windows(r["path"], freestyle_detector(r["person"]))[0] for s, r in frees.items()}

    print(f"training: {len(base)} drilled + none windows {base.label.value_counts().to_dict()}")
    print(f"          + {len(train_free)} freestyle sessions "
          f"(rw {sum(frees[s]['person'] == 'rw' for s in train_free)}, mf {sum(frees[s]['person'] == 'mf' for s in train_free)})"
          f", self-trained {args.rounds} rounds")
    print(f"test:     {len(test)} freestyle sessions, never used in training:")
    for s in test:
        print("   ", s)

    def allowed(s):
        r = frees[s]   # this wrist's classes that have training data
        return [c for c in allowed_classes(r["wrist"], r["stance"], off) if c in trained]

    def train(seed):
        m = make_model(seed).fit(base[cols], base.label)
        for _ in range(args.rounds):
            extra = []
            for s in train_free:
                f = feats[s]
                if len(f):
                    _, P, cls = predict_allowed(m, f[cols], allowed(s))
                    labels = constrained_labels(P, cls, watch_counts(frees[s]["counts"], off))[0]
                    extra.append(f[cols].assign(label=labels))
            d = pd.concat([base, *extra], ignore_index=True)
            m = make_model(seed).fit(d[cols], d.label)
        return m

    rows, models = [], []
    for seed in range(args.seeds):
        m = train(seed)
        models.append(m)
        for s in test:
            f = feats[s]
            pred = predict_allowed(m, f[cols], allowed(s))[0] if len(f) else np.array([])
            true = watch_counts(frees[s]["counts"], off)
            for c in allowed(s):
                if c == NONE:
                    continue
                rows.append(dict(seed=seed, session=s, person=frees[s]["person"], type=c,
                                 true=true.get(c, 0), pred=int((pred == c).sum())))
            rows.append(dict(seed=seed, session=s, person=frees[s]["person"], type="(detected)",
                             true=sum(true.values()), pred=len(pred)))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.out, "test_counts_all_seeds.csv"), index=False)

    per = res.groupby(["person", "session", "type"], sort=False)[["true", "pred"]].mean()
    per["error"] = per.pred - per.true
    print(f"\n=== Test sessions: true vs predicted count per punch type (mean of {args.seeds} model seeds) ===")
    print(per.round(1).to_string())
    per.round(2).to_csv(os.path.join(args.out, "test_sessions.csv"))

    punches = res[res.type != "(detected)"]
    s_lvl = punches.groupby(["seed", "person", "type", "session"])[["true", "pred"]].sum()
    s_lvl["abs_err"] = (s_lvl.pred - s_lvl.true).abs()
    by_seed = s_lvl.groupby(["seed", "person", "type"]).sum()
    tot = by_seed.groupby(["person", "type"]).mean()
    for p in tot.index.get_level_values(0).unique():
        tot.loc[(p, "ALL"), :] = by_seed.xs(p, level=1).groupby("seed").sum().mean()
    tot = tot.sort_index()
    tot["net"] = tot.pred - tot.true
    tot["error_pct"] = 100 * tot.abs_err / tot.true.clip(lower=1)
    print("\n=== Combined over test sessions (abs_err = sum of per-session |pred - true|) ===")
    print(tot[["true", "pred", "net", "abs_err", "error_pct"]].round(1).to_string())
    tot.round(2).to_csv(os.path.join(args.out, "test_summary.csv"))

    joblib.dump(dict(model=models[0], cols=cols, use_off_hand=off, test_sessions=test),
                os.path.join(args.out, "model.joblib"))
    with open(os.path.join(args.out, "split.txt"), "w") as fh:
        fh.write("test sessions (never trained on):\n" + "\n".join(test)
                 + "\n\ntraining freestyle sessions:\n" + "\n".join(train_free))
    print(f"\nSaved results, split and model (trained without the test sessions) to {args.out}")


if __name__ == "__main__":
    main()
