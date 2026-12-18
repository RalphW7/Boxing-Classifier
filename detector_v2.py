"""Punch detector v2 for freestyle recordings.

This is the default detector: punchclf.detect calls it (punchclf.DET_FREESTYLE = DET). It uses the same activity signal as v1:
    activity = |rotation rate| + acc_w * |user acceleration|, smoothed over 80 ms.

What changed from v1:
  1. Dip rule. A short minimum gap (0.3 s) finds every candidate peak. Two neighbouring peaks are
     then treated as one punch unless the activity between them drops below
     valley_ratio x the smaller peak. A double jab dips back down between the punches, but the
     extension and retraction bumps of one punch don't, so they get merged.
  2. Return rule (optional, on by default). A peak that comes within return_win_s of a bigger peak
     and is smaller than return_ratio x that peak is treated as the arm coming back to guard.
     Malachi's punches have a separate return-to-guard peak with a real dip before it, so the dip
     rule alone can't remove it. Set return_ratio=0 to turn this rule off.

Use DET for freestyle recordings. For drilled single-punch sessions, keep v1's DET_SINGLE
(0.8 s gap): no single setting matched it on Malachi's drilled data (see the README notes).
"""
import numpy as np
from scipy.signal import find_peaks

# smooth_s 0.07 = 7 samples at 100 Hz. The settings were tuned on raw ~99.66 Hz data, where 0.08 s rounded down
# to 7 samples; after resampling to exactly 100 Hz, 0.08 s would be 8 samples and miss more punches.
DET = dict(smooth_s=0.07, acc_w=4, height_frac=0.4, min_gap_s=0.3, floor=1.5,
           valley_ratio=0.5, return_ratio=0.7, return_win_s=0.8)


def activity(rr, ua, fs, smooth_s, acc_w):
    a = np.linalg.norm(rr, axis=1) + acc_w * np.linalg.norm(ua, axis=1)
    k = max(1, int(smooth_s * fs))
    return np.convolve(a, np.ones(k) / k, "same")


def merge_by_valley(a, peaks, valley_ratio):
    """Merge neighbouring peaks unless the signal between them dips below valley_ratio x the smaller
    peak. When two peaks are merged, the taller one is kept."""
    kept = []
    for p in peaks:
        if kept:
            q = kept[-1]
            if a[q:p + 1].min() > valley_ratio * min(a[q], a[p]):   # no real dip -> same punch
                if a[p] > a[q]:
                    kept[-1] = p
                continue
        kept.append(p)
    return np.array(kept, dtype=int)


def drop_returns(a, peaks, fs, return_win_s, return_ratio):
    """Drop a peak that follows a bigger peak within return_win_s and is under return_ratio x its height."""
    kept = []
    for p in peaks:
        if kept and (p - kept[-1]) < return_win_s * fs and a[p] < return_ratio * a[kept[-1]]:
            continue
        kept.append(p)
    return np.array(kept, dtype=int)


def detect(t, rr, ua, smooth_s, acc_w, height_frac, min_gap_s, floor, valley_ratio,
           return_ratio=0.0, return_win_s=0.8):
    """Return (sample indices of punch peaks, sample rate)."""
    fs = 1.0 / np.median(np.diff(t))
    a = activity(rr, ua, fs, smooth_s, acc_w)
    h = max(floor, height_frac * np.percentile(a, 99))
    p, _ = find_peaks(a, height=h, distance=max(1, int(min_gap_s * fs)))
    p = merge_by_valley(a, p, valley_ratio)
    if return_ratio > 0:
        p = drop_returns(a, p, fs, return_win_s, return_ratio)
    return p, fs
