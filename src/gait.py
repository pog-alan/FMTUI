"""Gait-event detection from shank IMU, for H2 phase-gated switch decisions.

Mode switches in locomotion physically happen at a foot event (you commit to a
stair at heel contact), while spurious classifier flips happen mid-stride. So
permitting the committed mode to change only near a gait event should cut false
triggers without hurting true-switch lead.

We derive events from the shank sagittal-plane angular velocity (the dominant
gait rotation): per shank we auto-pick the gyro axis with the largest variance,
smooth-rectify it, and take threshold crossings with a refractory period. Events
from either leg open the gate. No scipy (sklearn/scipy DLLs are flaky here).
"""
from __future__ import annotations
import numpy as np
import data


def _shank_gyro_idx():
    cols = data.FEATURE_COLS
    return {leg: [cols.index(f"{leg}_Shank_G{a}") for a in ("y", "z", "x")]
            for leg in ("Right", "Left")}


def _moving_avg(x, w):
    if w <= 1:
        return x
    k = np.ones(w) / w
    return np.convolve(x, k, mode="same")


def _events_one(sig, fs):
    """Threshold-crossing gait events on one shank sagittal gyro signal."""
    sig = sig - np.mean(sig)
    env = _moving_avg(np.abs(sig), max(1, int(0.05 * fs)))      # 50 ms smooth
    if env.std() < 1e-9:
        return np.array([], int)
    thr = env.mean() + 0.3 * env.std()
    refr = int(0.30 * fs)                                       # >=300 ms apart
    above = env > thr
    rising = np.where((~above[:-1]) & (above[1:]))[0] + 1
    events, last = [], -refr
    look = int(0.15 * fs)
    for r in rising:
        seg = env[r:min(len(env), r + look)]
        pk = r + int(np.argmax(seg)) if len(seg) else r        # snap to swing peak
        if pk - last >= refr:
            events.append(pk); last = pk
    return np.array(events, int)


def gait_events(X, fs):
    """Combined gait-event sample indices from both shanks (sorted)."""
    ev = []
    for idxs in _shank_gyro_idx().values():
        ax = idxs[int(np.argmax([X[:, i].var() for i in idxs]))]  # sagittal = max var
        ev.append(_events_one(X[:, ax], fs))
    ev = [e for e in ev if len(e)]
    return np.sort(np.concatenate(ev)) if ev else np.array([], int)


def gate_mask_at(ends, events, fs, tol_pre_ms=120, tol_post_ms=200):
    """Boolean gate over window-end indices: open from tol_pre before to tol_post
    after any gait event (the swing->contact window where a switch is committable).
    Empty events -> always open (degrades to ungated)."""
    if len(events) == 0:
        return np.ones(len(ends), bool)
    pre = tol_pre_ms * fs / 1000.0
    post = tol_post_ms * fs / 1000.0
    de = ends[:, None] - events[None, :]
    return np.any((de >= -pre) & (de <= post), axis=1)
