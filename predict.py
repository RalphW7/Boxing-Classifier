"""Classify every punch in a new recording with the saved model.

Usage:
    python predict.py path/to/recording.zip          # a Sensor Logger zip export
    python predict.py path/to/folder_with_WristMotion
    python predict.py path/to/recording.zip --save-windows        # also save labeled windows (default folder)
    python predict.py path/to/recording.zip --save-windows DIR    # ... or into DIR/<label>/
    python predict.py path/to/recording.zip --person mf           # whose wrist/stance (default: name prefix)

Labels are limited to the person's own watch-wrist classes plus none (people.json "profiles").
"""
import argparse
import os
import shutil
import tempfile
import zipfile

import joblib

from punchclf import (LABELED_WINDOWS, NONE, ROOT, allowed_classes, freestyle_detector, person_id, predict_allowed,
                      profile, punch_windows, save_windows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recording")
    ap.add_argument("--model", default=os.path.join(ROOT, "results", "model.joblib"))
    ap.add_argument("--timeline", action="store_true", help="print each punch with its time")
    ap.add_argument("--save-windows", nargs="?", const=LABELED_WINDOWS, metavar="DIR",
                    help=f"save each punch window as DIR/<label>/<recording>_wNNN.csv (default {LABELED_WINDOWS})")
    ap.add_argument("--person", help="person id or name in people.json (default: the recording name's prefix)")
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    tmp = None
    path = args.recording
    session = os.path.basename(os.path.normpath(path))
    session = session[:-4] if session.endswith(".zip") else session
    person = person_id(args.person or session.split("_")[0])
    model = bundle["model"]
    try:
        prof = profile(person)
        allowed = [c for c in allowed_classes(prof["wrist"], prof["stance"], bundle.get("use_off_hand", False))
                   if c in model.classes_]   # only classes the model was trained on
    except (KeyError, ValueError) as e:
        print(f"warning: {e}. Labels are not limited to one wrist's classes (pass --person).")
        prof, allowed = dict(wrist=None, stance=None), list(model.classes_)
    if path.endswith(".zip"):
        tmp = tempfile.mkdtemp()
        with zipfile.ZipFile(path) as zf:
            name = next(n for n in zf.namelist() if n.endswith("WristMotion.csv"))
            with open(os.path.join(tmp, "WristMotion.csv"), "wb") as fh:
                fh.write(zf.read(name))
        path = tmp
    try:
        feats, times = punch_windows(path, freestyle_detector(person))  # detector v2 + person's settings
        pred, prob, cls = predict_allowed(model, feats[bundle["cols"]], allowed) if len(feats) else ([], None, [])
        if args.save_windows and len(feats):
            save_windows(path, session, times, pred, args.save_windows, probs=prob, classes=cls,
                         info=dict(person=person, **prof))
            print(f"Saved {len(pred)} labeled windows to {args.save_windows}/<label>/")
    finally:
        if tmp:
            shutil.rmtree(tmp)

    if args.timeline:
        for t, p in zip(times, pred):
            print(f"{t:7.2f}s  {p}")
    punches = [c for c in allowed if c != NONE]
    n_none = sum(1 for p in pred if p == NONE)
    print(f"\n{len(pred) - n_none} punches ({person}): "
          + ", ".join(f"{c} {sum(1 for p in pred if p == c)}" for c in punches) + f"  | {n_none} {NONE} detections")


if __name__ == "__main__":
    main()
