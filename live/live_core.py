"""Live punch detection: keeps a rolling buffer of watch data, finds new punches, classifies them."""
import os
import threading
from collections import deque

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from sklearn.ensemble import RandomForestClassifier

from punchclf import WINDOW_HALF_S, _raw_features, activity, shape_features

HERE = os.path.dirname(os.path.abspath(__file__))

# Activity = |rotation (rad/s)| + 4 * |acceleration (g)|, smoothed. Drilled jabs/hooks peak around 16-27,
# drilled crosses (other hand) around 4-8. Raise THRESHOLD if guard movements trigger, lower it to catch more.
THRESHOLD = float(os.environ.get("PUNCH_THRESHOLD", 8.0))
MIN_GAP_S = 0.3        # two punches can't be closer than this
BUFFER_S = 4.0         # seconds of history kept
SMOOTH_S, ACC_W = 0.08, 4


def train_model():
    df = pd.read_csv(os.path.join(HERE, "train_windows.csv"))
    cols = [c for c in df.columns if c not in ("label", "person")]
    m = RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced", random_state=0, n_jobs=-1)
    return m.fit(df[cols], df.label), cols


class LiveDetector:
    def __init__(self, model=None, cols=None, threshold=THRESHOLD):
        self.model, self.cols = (model, cols) if model is not None else train_model()
        self.threshold = threshold
        self.buf = deque()            # (t_seconds, rr[3], ua[3], g[3])
        self.last_emit_t = -1e9
        self.lock = threading.Lock()
        self.samples = 0

    def add(self, t, rr, ua, g):
        with self.lock:
            if self.buf and t <= self.buf[-1][0]:
                return  # drop duplicates / out-of-order samples
            self.buf.append((t, rr, ua, g))
            self.samples += 1
            while self.buf and self.buf[-1][0] - self.buf[0][0] > BUFFER_S:
                self.buf.popleft()

    def poll(self):
        """Return a list of newly finished punches: dicts with time, label, confidence, strength."""
        with self.lock:
            if len(self.buf) < 50:
                return []
            t = np.array([s[0] for s in self.buf])
            rr = np.array([s[1] for s in self.buf])
            ua = np.array([s[2] for s in self.buf])
            g = np.array([s[3] for s in self.buf])
        fs = 1.0 / np.median(np.diff(t))
        a = activity(rr, ua, fs, SMOOTH_S, ACC_W)
        peaks, _ = find_peaks(a, height=self.threshold, distance=max(1, int(MIN_GAP_S * fs)),
                              prominence=0.5 * self.threshold)
        out = []
        for i in peaks:
            tp = t[i]
            # wait until the whole feature window has arrived, and skip punches already reported
            if tp > t[-1] - WINDOW_HALF_S or tp <= self.last_emit_t + MIN_GAP_S:
                continue
            feats = shape_features(pd.DataFrame([_raw_features(t, rr, ua, g, i, fs, WINDOW_HALF_S)]))
            proba = self.model.predict_proba(feats[self.cols])[0]
            k = int(np.argmax(proba))
            out.append(dict(t=float(tp), label=str(self.model.classes_[k]), confidence=float(proba[k]),
                            strength=float(a[i]), probs={str(c): float(p) for c, p in zip(self.model.classes_, proba)}))
            self.last_emit_t = tp
        return out
