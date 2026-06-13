"""H2 improvement: gait-phase-gated switch decisions to cut false triggers.

Same models/split as the H2 run, but the decision layer only commits a mode
change near a gait event (gait.py). We hold each trained model fixed and score
its dense prediction stream BOTH ungated and gated, so the comparison isolates
the decision layer. A switch is committed when the raw run is stable (>=k) AND a
gait gate is open; otherwise it is held pending until the next gate opening, so
true switches are delayed at most to the next foot event rather than dropped.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import data
import transition as tr
import gait
from train_transition import (build_split, windows_from_recs, train_gru, train_snn)
import encoding as enc

OUT = r"D:\cyberbone\results_taskA_h2_gating.json"
DECIMATE, WIN, TRAIN_STRIDE, EVAL_STRIDE, HORIZON_MS, EPOCHS = 2, 125, 50, 10, 100, 8
KS = (3, 5, 7)
# gate tolerances (pre_ms, post_ms) around each gait event; None = ungated.
# tighter gate -> open less often -> blocks more mid-stride flips.
GATE_TOLS = {"ungated": None, "gate40": (40, 80),
             "gate80": (80, 140), "gate120": (120, 200)}


def debounce_gated(preds, k, gate):
    """Like tr.debounce but a change commits only when the run is stable AND the
    gate is open; else it stays pending until the next open sample."""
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
        if run_len >= k and run_val != cur and gate[i]:
            cur = run_val
        committed[i] = cur
    return committed


def score(raw_trials, win, stride, fs, k, gate_tol):
    """Score precomputed (ends, raw, mt, events) at debounce k. gate_tol is None
    (ungated) or (pre_ms, post_ms). Mirrors transition.score_raw."""
    leads, detected, false_switch, steady = [], [], 0, 0.0
    pre_w, post_w = int(0.6 * fs / stride), int(0.4 * fs / stride)
    for ends, raw, mt, events in raw_trials:
        if gate_tol is not None:
            gmask = gait.gate_mask_at(ends, events, fs, *gate_tol)
            preds = debounce_gated(raw, k, gmask)
        else:
            preds = tr.debounce(raw, k)
        trans = tr.transitions_in_trial(mt)
        tr_ends = [t[0] for t in trans]
        for (t0, a, b) in trans:
            if not (a in tr.LOCO and b in tr.LOCO):
                continue
            j0 = np.searchsorted(ends, t0)
            lo, hi = max(0, j0 - pre_w), min(len(preds), j0 + post_w)
            seg = preds[lo:hi]
            commit_j = None
            for j in range(len(seg)):
                if seg[j] == b and (j == 0 or seg[j - 1] != b):
                    commit_j = lo + j; break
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
            if seg_mode[0] != seg_mode[-1] or int(seg_mode[-1]) not in tr.LOCO:
                prev = None; continue
            if len(tr_arr) and np.min(np.abs(tr_arr - e)) < guard:
                prev = None; continue
            cur = int(seg_mode[-1]); steady += stride / fs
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
        "false_switch_per_min": float(false_switch / (steady / 60 + 1e-9)),
        "steady_min": steady / 60,
    }


def collect(predict_fn, recs, win, stride, fs):
    """Dense raw predictions + gait events per trial (ends, raw, mt, events)."""
    out = []
    for rec in recs:
        X, mode, tid = rec["X"], rec["mode"], rec["trial_id"]
        for t in np.unique(tid):
            sel = np.where(tid == t)[0]
            Xt, mt = X[sel[0]:sel[-1] + 1], mode[sel[0]:sel[-1] + 1]
            ends, rawp = tr.dense_predict_trial(predict_fn, Xt, win, stride)
            if len(ends):
                out.append((ends, rawp, mt, gait.gait_events(Xt, fs)))
    return out


def sweep(predict_fn, recs, fs):
    raw = collect(predict_fn, recs, WIN, EVAL_STRIDE, fs)
    res = {}
    for tag, tol in GATE_TOLS.items():
        for k in KS:
            res[f"{tag}/k{k}"] = score(raw, WIN, EVAL_STRIDE, fs, k, tol)
    return res


def main():
    fs = 1000 / DECIMATE
    H = int(HORIZON_MS * fs / 1000)
    recs, roles = build_split(DECIMATE)
    print(f"fs={fs:.0f} gate_tols={GATE_TOLS}  roles:",
          {s: r for s, r in roles.items() if r != "train"}, flush=True)

    Xc, yc = windows_from_recs(recs["train"], WIN, TRAIN_STRIDE, 0)
    Xa, ya = windows_from_recs(recs["train"], WIN, TRAIN_STRIDE, H)
    stats = enc.EncStats(Xc)
    print(f"train windows current={len(Xc)} anticip={len(Xa)}", flush=True)

    results = {}
    print("\n[GRU/current]", flush=True)
    _, p = train_gru(Xc, yc, stats, EPOCHS); results["GRU/current"] = sweep(p, recs["test"], fs)
    print("[SNN/current]", flush=True)
    _, p = train_snn(Xc, yc, stats, EPOCHS); results["SNN/current"] = sweep(p, recs["test"], fs)
    print("[GRU/anticip]", flush=True)
    _, p = train_gru(Xa, ya, stats, EPOCHS); results["GRU/anticip"] = sweep(p, recs["test"], fs)

    json.dump({"config": {"decimate": DECIMATE, "win": WIN, "eval_stride": EVAL_STRIDE,
                          "horizon_ms": HORIZON_MS, "epochs": EPOCHS, "gate_tols_ms": GATE_TOLS},
               "fs": fs, "test_subjects": [s for s, r in roles.items() if r == "test"],
               "results": results}, open(OUT, "w"), indent=2)

    print("\n==== gate-tolerance sweep (test subjects, loco transitions) ====", flush=True)
    for name, sw in results.items():
        print(f"\n{name}:", flush=True)
        for k in KS:
            row = "  k={}: ".format(k) + "  ".join(
                f"{tag}=[lead{sw[f'{tag}/k{k}']['lead_ms_median']:+.0f} "
                f"f{sw[f'{tag}/k{k}']['false_switch_per_min']:.0f}/min]"
                for tag in GATE_TOLS)
            print(row, flush=True)
    print("\nsaved", OUT, flush=True)


if __name__ == "__main__":
    main()
