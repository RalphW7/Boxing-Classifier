"""Stream a saved Sensor Logger recording to the live server in real time, like the app would.
Lets you test the display without the watch.

    python replay.py recording.zip                # or a folder containing WristMotion.csv
    python replay.py recording.zip --speed 2      # twice as fast
"""
import argparse
import io
import json
import os
import time
import urllib.request
import zipfile

import pandas as pd


def read_wrist(path):
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as zf:
            name = next(n for n in zf.namelist() if n.endswith("WristMotion.csv"))
            return pd.read_csv(io.BytesIO(zf.read(name)))
    return pd.read_csv(os.path.join(path, "WristMotion.csv"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recording")
    ap.add_argument("--url", default="http://localhost:8000/data")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--batch-ms", type=int, default=200, help="how often to send, like Sensor Logger's push interval")
    args = ap.parse_args()

    w = read_wrist(args.recording)
    keys = [c for c in w.columns if c not in ("time", "seconds_elapsed")]
    t_rec = w.seconds_elapsed.values
    # re-stamp with the current clock so the server can measure latency
    start_wall = time.time()
    i, n = 0, len(w)
    print(f"Replaying {n} samples ({t_rec[-1] - t_rec[0]:.0f} s) to {args.url}")
    while i < n:
        elapsed = (time.time() - start_wall) * args.speed
        j = i
        while j < n and t_rec[j] - t_rec[0] <= elapsed:
            j += 1
        if j > i:
            payload = [{"name": "wristmotion",
                        "time": int((start_wall + (t_rec[k] - t_rec[0]) / args.speed) * 1e9),
                        "values": {c: float(w[c].iat[k]) for c in keys}} for k in range(i, j)]
            req = urllib.request.Request(args.url, data=json.dumps({"payload": payload}).encode(),
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=5).read()
            i = j
        time.sleep(args.batch_ms / 1000)
    print("done")


if __name__ == "__main__":
    main()
