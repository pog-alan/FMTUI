"""ENABL3S data pipeline for Task A (locomotion mode classification).

Loads the post-processed circuit CSVs, keeps the 44 wearable-sensor channels
(14 EMG + 30 IMU) that a cheap exoskeleton rig could actually carry, and slices
them into fixed windows labelled by the locomotion mode at the window's end
(causal: predict the present mode from the recent past).

Goniometer angles/velocities are deliberately excluded from the inputs: they are
the prediction *targets* for Tasks B/C and are not available on the planned
self-collected hardware, so feeding them here would inflate the baseline.

Mode codes (from ENABL3S Description.docx):
    0=Sitting 1=Level-walk 2=Ramp-ascent 3=Ramp-descent
    4=Stair-ascent 5=Stair-descent 6=Standing
"""
from __future__ import annotations
import glob
import os
import numpy as np
import pandas as pd

FS = 1000  # Hz, native rate of the merged post-processed signals

EMG_COLS = [
    "Right_TA", "Right_MG", "Right_SOL", "Right_BF", "Right_ST", "Right_VL", "Right_RF",
    "Left_TA", "Left_MG", "Left_SOL", "Left_BF", "Left_ST", "Left_VL", "Left_RF",
]
IMU_COLS = [
    f"{side}_{loc}_{ax}"
    for side, loc in [("Right", "Shank"), ("Right", "Thigh"),
                      ("Left", "Shank"), ("Left", "Thigh")]
    for ax in ["Ax", "Ay", "Az", "Gy", "Gz", "Gx"]
] + [f"Waist_{ax}" for ax in ["Ax", "Ay", "Az", "Gy", "Gz", "Gx"]]
FEATURE_COLS = EMG_COLS + IMU_COLS  # 44 channels
N_EMG = len(EMG_COLS)

MODE_NAMES = {0: "Sit", 1: "LevelWalk", 2: "RampAsc", 3: "RampDesc",
              4: "StairAsc", 5: "StairDesc", 6: "Stand"}
N_CLASSES = 7


def subject_ids(root: str) -> list[str]:
    return sorted(
        d for d in os.listdir(root)
        if d.startswith("AB") and os.path.isdir(os.path.join(root, d))
    )


def load_subject(root: str, sid: str) -> dict:
    """Load all circuit trials for one subject into a continuous record.

    Returns dict with:
      X         : (N, 44) float32 raw sensor signals
      mode      : (N,)    int8 locomotion-mode label per sample
      trial_id  : (N,)    int32 circuit index (windows must not cross trials)
    """
    proc_dir = os.path.join(root, sid, sid, "Processed")
    files = sorted(glob.glob(os.path.join(proc_dir, "*_post.csv")))
    if not files:
        raise FileNotFoundError(f"no Processed CSVs for {sid} under {proc_dir}")
    Xs, modes, tids = [], [], []
    for tid, f in enumerate(files):
        df = pd.read_csv(f, usecols=FEATURE_COLS + ["Mode"])
        Xs.append(df[FEATURE_COLS].to_numpy(np.float32))
        modes.append(df["Mode"].to_numpy(np.int8))
        tids.append(np.full(len(df), tid, np.int32))
    return {
        "X": np.concatenate(Xs),
        "mode": np.concatenate(modes),
        "trial_id": np.concatenate(tids),
        "sid": sid,
    }


def make_windows(rec: dict, win: int, stride: int,
                 pure_only: bool = True):
    """Slice a subject record into (window, label) pairs.

    win, stride in samples. Label = mode at the last sample of the window.
    pure_only: keep only windows whose samples are all the same mode (clean
    steady-state classification); transition windows are handled separately for
    the early-prediction task.
    """
    X, mode, tid = rec["X"], rec["mode"], rec["trial_id"]
    starts = []
    n = len(X)
    i = 0
    while i + win <= n:
        sl = slice(i, i + win)
        # window must stay inside one trial
        if tid[i] == tid[i + win - 1]:
            if not pure_only or (mode[sl] == mode[i + win - 1]).all():
                starts.append(i)
        i += stride
    starts = np.asarray(starts, np.int64)
    # gather windows: (M, win, 44)
    idx = starts[:, None] + np.arange(win)[None, :]
    Xw = X[idx]                      # (M, win, 44)
    yw = mode[starts + win - 1]      # (M,)
    return Xw.astype(np.float32), yw.astype(np.int64)


def standardize_fit(Xw: np.ndarray):
    """Per-channel mean/std over training windows. Xw: (M, win, C)."""
    mu = Xw.reshape(-1, Xw.shape[-1]).mean(0)
    sd = Xw.reshape(-1, Xw.shape[-1]).std(0) + 1e-6
    return mu.astype(np.float32), sd.astype(np.float32)


def standardize_apply(Xw, mu, sd):
    return (Xw - mu) / sd
