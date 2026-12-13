"""Turn a folder of Sensor Logger exports into data/single, data/freestyle and data/none.

Usage:
    python prepare_data.py path/to/zips --clean    # e.g. the downloaded "Recordings" Drive folder
    python prepare_data.py path/to/Data --clean    # extracted recording folders (each with WristMotion.csv) work too

Only WristMotion.csv is kept from each recording, so location, audio and phone sensor files never land in data/.
Each prepared recording also gets a meta.json: person, wrist, stance, kind, label and true counts per class.

Filename rules (the part before the "-YYYY-MM-DD..." timestamp):
    <person>_<punch><count>               -> single-punch session, e.g. rw_hooks_50, malachi_rightHook_50
    <person>_..._<punch><n>_<punch><n>    -> freestyle session, e.g. rw_freestyle_jabs32_hooks3_uppercuts5
    <person>_noPunches                    -> no-punch session (class "none")
Punch words: jab, cross, hook, uppercut (plural and "_" before the number are fine).

Classes depend on the person: people.json maps long names to short IDs ("aliases") and gives each person's
watch wrist and stance ("profiles"). The same word becomes a different class per wrist, e.g. "hook" is
left_hook for rw (left wrist, orthodox) and right_hook for mf (right wrist, southpaw). See punchclf.PROFILE_CLASSES.
If a recording sits in a class folder (FOLDER_CLASSES, e.g. Data/Left_Hooks/), the folder decides the class.
"""
import argparse
import glob
import io
import json
import os
import re
import shutil
import zipfile

import pandas as pd

from punchclf import COUNT_RE, DATA, NONE, PROFILE_CLASSES, class_counts, person_id, profile, word_counts

TS_RE = re.compile(r"-(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})")
NO_PUNCH_RE = re.compile(r"no_?punch", re.I)

# Class folders in the shared Data/ layout. Folder name = class.
FOLDER_CLASSES = {
    "Jabs": "left_jab", "Left_Hooks": "left_hook", "Left_Upper_Cuts": "left_uppercut",
    "Southpaw_Jabs": "southpaw_jab", "Right_Hooks": "right_hook", "Southpaw_Crosses": "southpaw_cross",
    "No_Punches": NONE,
}


def folder_class(path, src):
    """Class given by the first class folder on the way from src to this recording, if any."""
    rel = os.path.relpath(path, src)
    for part in rel.replace("\\", "/").split("/")[:-1]:
        if part in FOLDER_CLASSES:
            return FOLDER_CLASSES[part]
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="folder containing Sensor Logger .zip exports or extracted recording folders "
                                "(searched recursively)")
    ap.add_argument("--out", default=DATA)
    ap.add_argument("--clean", action="store_true", help="delete existing data/ first")
    args = ap.parse_args()

    if args.clean and os.path.isdir(args.out):
        shutil.rmtree(args.out)
    zips = sorted(glob.glob(os.path.join(args.src, "**", "*.zip"), recursive=True))
    folders = sorted(os.path.dirname(p) for p in
                     glob.glob(os.path.join(args.src, "**", "WristMotion.csv"), recursive=True))
    if not zips and not folders:
        raise SystemExit(f"No .zip files or recording folders with WristMotion.csv found under {args.src}")

    kept = skipped = 0
    for z in zips + folders:
        is_zip = z.endswith(".zip")
        base = os.path.splitext(os.path.basename(z))[0] if is_zip else os.path.basename(z)
        m = TS_RE.search(base)
        stem, stamp = (base[: m.start()], m.group(1)) if m else (base, "")
        person = person_id(stem.split("_")[0])
        try:
            prof = profile(person)
        except (KeyError, ValueError) as e:
            print(f"skip  {base}: {e}"); skipped += 1; continue
        words, fcls = word_counts(stem), folder_class(z, args.src)
        multi = len(COUNT_RE.findall(stem)) > 1

        if fcls == NONE or NO_PUNCH_RE.search(stem):
            kind, label, counts = "none", NONE, {}
            name = f"{person}_{NONE}"
        elif not words:
            print(f"skip  {base}: no punch counts in name"); skipped += 1; continue
        elif multi or "freestyle" in stem.lower():
            kind, label, counts = "freestyle", None, class_counts(words, **prof)
            name = f"{person}_" + "_".join(f"{w}{n}" for w, n in words.items())
        else:
            kind, counts = "single", class_counts(words, **prof)
            label = next(iter(counts))
            if fcls and fcls != label:
                print(f"note  {base}: name says {label}, folder says {fcls}; using the folder")
                counts, label = {fcls: counts[label]}, fcls
            if label not in PROFILE_CLASSES[(prof["wrist"], prof["stance"])].values():
                print(f"note  {base}: {label} is not a {prof['wrist']}-wrist {prof['stance']} class")
            name = f"{person}_{label}{counts[label]}"
        name += f"_{stamp}" if stamp else ""

        if is_zip:
            with zipfile.ZipFile(z) as zf:
                wm = [n for n in zf.namelist() if n.endswith("WristMotion.csv")]
                if not wm:
                    print(f"skip  {base}: no WristMotion.csv (watch not recording?)"); skipped += 1; continue
                raw = zf.read(wm[0])
        else:
            with open(os.path.join(z, "WristMotion.csv"), "rb") as fh:
                raw = fh.read()
        if len(pd.read_csv(io.BytesIO(raw))) < 100:
            print(f"skip  {base}: WristMotion.csv is empty (start the recording on the watch)"); skipped += 1; continue
        dst = os.path.join(args.out, kind, name)
        os.makedirs(dst, exist_ok=True)
        with open(os.path.join(dst, "WristMotion.csv"), "wb") as fh:
            fh.write(raw)
        with open(os.path.join(dst, "meta.json"), "w") as fh:
            json.dump(dict(kind=kind, person=person, **prof, label=label, counts=counts, source=base), fh, indent=1)
        print(f"{kind:9s} {name:50s} " + (label or ", ".join(f"{c} {n}" for c, n in counts.items())))
        kept += 1
    print(f"\n{kept} recordings ready in {args.out}, {skipped} skipped")


if __name__ == "__main__":
    main()
