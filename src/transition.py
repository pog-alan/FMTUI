"""H2: mode-transition early prediction harness.

Idea: relabel windows ending shortly BEFORE a mode transition with the UPCOMING
mode (anticipatory labels). A model trained this way must read pre-transition
cues (the body preparing to step up) and commit to the new mode before the
physical switch. We then measure, on held-out subjects:

  lead time  : how many ms before the true transition the prediction commits to
               the upcoming mode (positive = early; the H2 selling metric)
  false-trig : spurious mode switches per minute during steady locomotion

The "valuable" transitions for an exoskeleton are LevelWalk <-> stairs/ramp
(about-to-climb); sit/stand are trivial and reported separately.
"""
from __future__ import annotations
import numpy as np
import data

# locomotion transitions that matter (exclude trivial sit/stand)
LOCO = {1, 2, 3, 4, 5}  # LevelWalk, Ramp asc/desc, Stair asc/desc


def decimate_record(rec, dec):
    return {"X": rec["X"][::dec], "mode": rec["mode"][::dec],
            "trial_id": rec["trial_id"][::dec], "sid": rec["sid"]}


def transitions_in_trial(mode):
    """Return list of (idx, from_mode, to_mode) where mode changes."""
    chg = np.where(np.diff(mode) != 0)[0]
    return [(int(i + 1), int(mode[i]), int(mode[i + 1])) for i in chg]


def make_windows(rec, win, stride, horizon=0):
    """Sliding windows over the continuous stream.

    Label = mode at window end. If horizon>0 (samples), windows ending within
    `horizon` before a transition are relabelled to the UPCOMING mode
    (anticipatory). Windows never cross trial boundaries.
    """
    X, mode, tid = rec["X"], rec["mode"], rec["trial_id"]
    Xs, ys = [], []
    for t in np.unique(tid):
        sel = np.where(tid == t)[0]
        s0, s1 = sel[0], sel[-1] + 1
        Xt, mt = X[s0:s1], mode[s0:s1]
        trans = transitions_in_trial(mt)            # (idx, a, b) in local coords
        tr_idx = np.array([tr[0] for tr in trans], np.int64)
        tr_to = np.array([tr[2] for tr in trans], np.int64)
        n = len(Xt)
        e = win
        while e <= n:
            lbl = int(mt[e - 1])
            if horizon > 0 and len(tr_idx):
                # nearest transition strictly after window end, within horizon
                ahead = tr_idx[(tr_idx >= e) & (tr_idx - (e - 1) <= horizon)]
                if len(ahead):
                    lbl = int(tr_to[np.searchsorted(tr_idx, ahead[0])])
            Xs.append(Xt[e - win:e])
            ys.append(lbl)
            e += stride
    return np.asarray(Xs, np.float32), np.asarray(ys, np.int64)


def dense_predict_trial(predict_fn, Xt, win, stride):
    """Return (end_idx array, pred array) sliding densely over one trial.
    predict_fn: (M,win,C) float32 -> (M,) int predictions."""
    ends, idxs = [], []
    e = win
    while e <= len(Xt):
        idxs.append(e - win); ends.append(e - 1); e += stride
    if not idxs:
        return np.array([]), np.array([])
    starts = np.array(idxs)
    W = Xt[starts[:, None] + np.arange(win)[None, :]]
    return np.array(ends), predict_fn(W.astype(np.float32))


def debounce(preds, k):
    """Hysteresis decision: output mode only changes after k consecutive
    identical raw predictions (mirrors a real controller's debounce). Returns a
    committed-mode stream of the same length."""
    if len(preds) == 0:
        return preds
    committed = np.empty_like(preds)
    cur = preds[0]
    run_val, run_len = preds[0], 1
    for i in range(len(preds)):
        if preds[i] == run_val:
            run_len += 1
        else:
            run_val, run_len = preds[i], 1
        if run_len >= k:
            cur = run_val
        committed[i] = cur
    return committed


def collect_raw(predict_fn, rec, win, stride):
    """Run dense inference once per trial; return list of (ends, raw, mode)."""
    X, mode, tid = rec["X"], rec["mode"], rec["trial_id"]
    out = []
    for t in np.unique(tid):
        sel = np.where(tid == t)[0]
        Xt = X[sel[0]:sel[-1] + 1]
        mt = mode[sel[0]:sel[-1] + 1]
        ends, raw = dense_predict_trial(predict_fn, Xt, win, stride)
        if len(ends):
            out.append((ends, raw, mt))
    return out


def score_raw(raw_trials, win, stride, fs, debounce_k=5,
              search_pre=0.6, search_post=0.4, loco_only=True):
    """Score precomputed raw predictions at a given debounce_k (cheap sweep)."""
    leads, detected = [], []
    false_switch = 0
    steady_seconds = 0.0
    pre_w = int(search_pre * fs / stride)
    post_w = int(search_post * fs / stride)
    for ends, raw, mt in raw_trials:
        preds = debounce(raw, debounce_k)
        trans = transitions_in_trial(mt)
        tr_ends = [t[0] for t in trans]
        for (t0, a, b) in trans:
            if loco_only and not (a in LOCO and b in LOCO):
                continue
            j0 = np.searchsorted(ends, t0)
            lo, hi = max(0, j0 - pre_w), min(len(preds), j0 + post_w)
            seg = preds[lo:hi]
            commit_j = None
            for j in range(len(seg)):
                if seg[j] == b and (j == 0 or seg[j - 1] != b):
                    commit_j = lo + j
                    break
            if commit_j is None:
                detected.append(0); leads.append(np.nan)
            else:
                leads.append((t0 - ends[commit_j]) * 1000.0 / fs); detected.append(1)
        guard = int(0.3 * fs)
        tr_arr = np.array(tr_ends) if tr_ends else np.array([], int)
        prev = None
        for idx in range(len(ends)):
            e = ends[idx]
            seg_mode = mt[e - win + 1:e + 1]
            if seg_mode[0] != seg_mode[-1] or int(seg_mode[-1]) not in LOCO:
                prev = None; continue
            if len(tr_arr) and np.min(np.abs(tr_arr - e)) < guard:
                prev = None; continue
            cur = int(seg_mode[-1]); steady_seconds += stride / fs
            p = int(preds[idx])
            if prev is not None and p != prev and p != cur:
                false_switch += 1
            prev = p
    leads = np.array(leads, float)
    valid = leads[~np.isnan(leads)]
    return {
        "n_trans": len(detected),
        "detect_rate": float(np.mean(detected)) if detected else 0.0,
        "lead_ms_median": float(np.median(valid)) if len(valid) else float("nan"),
        "lead_ms_p25": float(np.percentile(valid, 25)) if len(valid) else float("nan"),
        "lead_ms_p75": float(np.percentile(valid, 75)) if len(valid) else float("nan"),
        "frac_lead_ge_100ms": float(np.mean(valid >= 100)) if len(valid) else float("nan"),
        "false_switch_per_min": float(false_switch / (steady_seconds / 60 + 1e-9)),
        "steady_min": steady_seconds / 60,
    }
