# Punch classifier starter (Apple Watch + Sensor Logger)

Build a classifier for boxing punches (jab, cross, hook, uppercut) from Apple Watch motion data recorded
with the [Sensor Logger](https://apps.apple.com/app/sensor-logger/id1531582925) app. Train on drilled
single-punch sessions, test on freestyle sessions.

This repo has the plumbing (data prep, punch detection, evaluation). **Your job is the features and the
model.**

**Do I need to label windows?** No. The Drive files are full recordings, and that's on purpose. The code
finds each punch, cuts a 0.5 s window around it, and labels it from the filename (every window in
`rw_hook_50` is a hook). You only write what to compute from each window, in `extract_features`.

## Setup

```bash
git clone https://github.com/MalachiAflynn/punch-classifier-starter.git && cd punch-classifier-starter
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Get the data

Download the **328 FINAL > Labeled Data** folder from the shared Drive (ask Malachi for access). It has one
folder per person, and the filenames are the labels. Then:

```bash
python prepare_data.py ~/Downloads/"Labeled Data" --clean   # -> data/single, data/freestyle
python train_eval.py                                        # train on single, score freestyle
python predict.py path/to/recording.zip --timeline          # classify a new recording
```

Already-extracted recording folders (each with `WristMotion.csv`) work as `prepare_data.py` input too.

**Labeled windows:** after training, `train_eval.py` saves every detected freestyle punch window with the final
model's label as `labeled_windows/<label>/<session>_wNNN.csv` (raw `WristMotion.csv` rows of the +-0.25 s window,
plus `session`, `window`, `label`, `t_from_peak`), and `labeled_windows/index.csv` lists every window with its peak
time and class probabilities. Change the folder with `--windows-out`, or skip it with `--no-windows`. `predict.py
--save-windows [DIR]` does the same for a single new recording. Re-running replaces that session's old windows.

Recordings never go in git (`.gitignore` excludes `data/` and zips). `prepare_data.py` keeps only
`WristMotion.csv` from each zip.

## What to work on

| File | Status |
|---|---|
| `prepare_data.py` | Done. Sorts zips into single/freestyle by filename |
| `punchclf.detect` | Done. Finds punch peaks in rotation + acceleration. Default is detector v2 (`detector_v2.py`); drilled sessions use v1 (`DET_SINGLE`) |
| `punchclf.extract_features` | 15 orientation features that do not depend on punch strength. **Add DTW template features next** |
| `train_eval.make_model` | **Baseline random forest. Swap or tune it** |
| `train_eval.py` scoring | Done. Prints the score per person |

**Score:** freestyle files only give punch totals, so `train_eval.py` reports **mix match**: how closely
the predicted punch mix matches the true mix (1.0 = identical). It also prints a baseline of always
guessing jab. Beat it.

## The data

`WristMotion.csv` columns (~100 Hz): `seconds_elapsed`, `rotationRateX/Y/Z` (rad/s),
`accelerationX/Y/Z` (user acceleration in g, gravity removed), `gravityX/Y/Z` (g), quaternion, pitch,
roll, yaw.

Filename = label:
- Single-punch: `<person>_<punch>_<count>`, e.g. `rw_hook_50` (50 hooks, ~2 s in guard between them)
- Freestyle: `<person>_freestyle_<punch><n>_...`, e.g. `mf_freestyle_jab11_cross9_hook13`
- People: `mf` = Malachi, `rw` = Ralph

Things to know: the watch is on the lead (jab) hand, so crosses come from the other hand.

**Classes name the hand that threw the punch.** The watch is on a different wrist per person and the sensor
axes are mirrored between wrists, so no class is shared across wrists. `people.json` gives each person's
watch wrist and stance (`"profiles"`), and `punchclf.PROFILE_CLASSES` turns filename words into classes:

| Person | Watch wrist, stance | jab | hook | uppercut | cross |
|---|---|---|---|---|---|
| rw | left, orthodox | `left_jab` | `left_hook` | `left_uppercut` | `orthodox_cross` (off-hand) |
| mf | right, southpaw | `southpaw_jab` | `right_hook` | `right_uppercut` | `southpaw_cross` (off-hand) |

Plus `none` from no-punch sessions (`<person>_noPunches`). Crosses come from the hand without the watch, so
they're left out of training and of the true counts unless `train_eval.py --use-off-hand`. A window is only
ever labeled with its own wrist's classes or `none` (`punchclf.predict_allowed`). Add every new teammate to
`people.json` with their wrist and stance before running `prepare_data.py`.

## Live demo

`live/` shows each punch on the laptop screen about half a second after it's thrown (Apple Watch → Sensor
Logger HTTP streaming → `live/live_server.py` → browser). `live/camera/` is a webcam version that needs no watch.
See `live/README.md`. It uses its own, older model (`live/train_windows.csv`), not the one `train_eval.py` saves.

## Recording more data

1. Start the recording **on the watch** in Sensor Logger and export as **Zipped CSV**.
2. Same wrist and stance for every recording.
3. Single-punch sessions: about 50 of one punch, back to guard ~2 s between punches.
4. Turn **off Microphone and Location**.
5. Name the export as above. Add long names to `people.json` (e.g. `"malachi": "mf"`).
