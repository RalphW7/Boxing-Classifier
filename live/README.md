# Punch Live

Throw a punch and the laptop screen shows **JAB / HOOK / UPPERCUT / CROSS** about half a second later.

Apple Watch → Sensor Logger on iPhone (HTTP streaming) → `live_server.py` on your laptop → browser page.

## 1. Set up (once)

```bash
cd live
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Test it without the watch first

Terminal 1:
```bash
source .venv/bin/activate
python live_server.py
```
Open **http://localhost:8000** in your browser.

Terminal 2 (replays a recorded session as if it were live):
```bash
source .venv/bin/activate
python replay.py ../data/freestyle/mf_jab33_cross9_hook25_2026-12-12_15-58-52
```
Punches should start popping up on the page. That's one of Malachi's freestyle sessions (33 jabs, 9 crosses, 25 hooks)
after `python prepare_data.py` has filled `data/`. Any Sensor Logger zip or folder with `WristMotion.csv` works too.

## 3. Go live with the watch

1. Phone and laptop on the **same Wi-Fi**. (Eduroam often blocks device-to-device traffic. If nothing arrives, use your phone's hotspot and connect the laptop to it.)
2. Start `python live_server.py`. It prints a line like `Sensor Logger URL: http://10.0.0.12:8000/data`.
3. In Sensor Logger on the iPhone: **Settings → Data Streaming → HTTP Push**, turn it on and paste that URL.
   Set the push interval as low as it goes (around 200 ms).
4. On the Logger screen, turn on **Wrist Motion (watch)**. Turn off Microphone and Location.
5. Start recording from the **phone** (streaming goes through the phone), with the watch on the same wrist you trained with.
6. Watch the server terminal. It prints the sensor names it receives. You want to see a `wrist...` name and then lines like `#  1  JAB  87%`.

If the terminal says `no wrist motion in the stream`, the watch data isn't being streamed. Copy the printed sensor names and send them to Claude.

## Tuning

- **Too many fake punches** (guard movements or bouncing counted): `PUNCH_THRESHOLD=10 python live_server.py`
- **Missing punches:** `PUNCH_THRESHOLD=6 python live_server.py`
- Default is 8. On the recorded freestyle sessions, 8 detected 674 punches for Ralph's 611 and 274 for Malachi's 290.

## How it works

- `live_core.py` keeps the last 4 s of wrist data, looks for motion peaks above the threshold, waits 0.25 s after each
  peak so the full window is in, then classifies it with the same features and random forest as the
  punch classifier (its own copy of the features in `live/punchclf.py`) (trained at startup from `train_windows.csv`, 306 drilled punches from Ralph and Malachi).
- `live_server.py` receives Sensor Logger's HTTP push at `/data`, pushes each punch to the page over `/events`,
  and shows connection info at `/status`.
- `index.html` is the display: big label, confidence, delay, running counts, history.

Tested by replaying all 25 freestyle recordings through the live code: about 0.95 punch-mix match on Ralph's sessions and
0.72 on Malachi's, the same as the offline model. Delay from punch to screen was about 0.45 s on replay;
real streaming will add the phone's push interval and Wi-Fi lag.

Known limits: crosses mostly show up wrong or not at all (thrown by the non-watch hand), and it works best for the two
people whose punches it was trained on.

---

# Punch Cam (no watch, MacBook camera)

`camera/` is a browser version that uses the laptop webcam instead of the watch. Google's MediaPipe tracks your
shoulders, elbows and wrists, and each punch is classified from the wrist's path.

## Run it

```bash
cd live
python3 -m http.server 8001
```
Open **http://localhost:8001/camera/** in Chrome, click **Start camera** and allow camera access.
(It has to be opened through localhost, not by double-clicking the file, or the camera is blocked.)
The first start downloads the pose model, so it needs internet.

## Use it

- **Setup:** stand 2 to 3 m back, with head, shoulders, arms and hips in frame. Side-on or at an angle reads punches better
  than facing the camera straight on. Pick your stance (orthodox = left hand leads).
- **Out of the box it uses rules:** straight arm from the lead hand = jab, from the rear hand = cross, bent arm moving up =
  uppercut, bent arm swinging across = hook.
- **Trigger slider:** a punch counts when a wrist's speed passes the white line on the meter. Raise it if guard movements count,
  lower it if punches are missed.
- **Train it on your punches:** type your name, tap **Record jab**, throw ~20 jabs with a pause between each, tap it again to
  stop. Repeat for each punch. Once two or more types have 5+ punches, it switches to a model trained on your recordings
  (k-nearest neighbours). **Check accuracy** shows how well it separates your recorded punches.
- **Share data:** **Export** saves your recorded punches as a .json file. Friends **Import** each other's files so the model
  learns from everyone. Recordings are kept in this browser until you **Clear all**. Only joint-position features are saved,
  no video.

## What's tested

The detection and classification code (`camera/punchcam.js`) was tested on simulated arm motion: 39 of 40 punches detected,
38 of 40 classified right with the rules, and 37 of 40 on a fresh session after training. The page was tested end to end
with a scripted fake pose model. It has **not** been tested on a real webcam yet, so expect to adjust the trigger slider,
and train it on your own punches for the best results.
