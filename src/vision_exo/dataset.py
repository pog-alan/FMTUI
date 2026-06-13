"""Build a labelled windowed dataset of kinematic features for training the
vision-native predictor.

Now: synthetic episodes from SyntheticGaitSource with randomised gait
"personality" (cadence / amplitude / phase / noise), so the trained model
generalises across cadence+amplitude rather than memorising one walker. Each
synthetic walker uses a distinct seed; train/eval split is by walker, so eval
walkers are unseen -- the same discipline as the ENABL3S subject-independent split.

Later: point `episodes_from_recording()` at saved WebcamPoseSource clips to train
on real data with the identical pipeline.
"""
from __future__ import annotations
import os, glob
import numpy as np
from .sources import SyntheticGaitSource
from .features import kin_to_features, N_FEATURES


def _episode_features(source, n_frames):
    feats, labels = [], []
    for _ in range(n_frames):
        kin = source.read()
        if kin is None:
            break
        feats.append(kin_to_features(kin)); labels.append(kin.mode_gt)
    return np.asarray(feats, np.float32), np.asarray(labels, np.int64)


def _window(feats, labels, win, stride):
    X, y = [], []
    for i in range(0, len(feats) - win + 1, stride):
        X.append(feats[i:i + win]); y.append(labels[i + win - 1])   # causal label
    return X, y


def synthetic_dataset(n_walkers=24, secs=24, fps=30, win=32, stride=4,
                      eval_frac=0.25, base_seed=0):
    """Returns dict with train/eval (X[N,win,8], y[N]) split by walker."""
    rng = np.random.default_rng(base_seed)
    n_eval = max(1, int(n_walkers * eval_frac))
    out = {"train": ([], []), "eval": ([], [])}
    for w in range(n_walkers):
        seed = int(rng.integers(1, 1_000_000))
        src = SyntheticGaitSource(fps=fps, cadence_hz=float(rng.uniform(0.7, 1.1)),
                                  amp_jitter=0.18, noise_std=0.03, seed=seed)
        feats, labels = _episode_features(src, secs * fps)
        Xs, ys = _window(feats, labels, win, stride)
        split = "eval" if w < n_eval else "train"
        out[split][0].extend(Xs); out[split][1].extend(ys)
    return {k: (np.asarray(xs, np.float32), np.asarray(ys, np.int64))
            for k, (xs, ys) in out.items()} | {"win": win, "fps": fps,
                                                "n_features": N_FEATURES}


def _group_key(fname):
    """Person/session tag = filename part before the first '_'.
    e.g. ab01_walk_01.npz -> 'ab01'; the default rec_<ts>.npz -> 'rec'."""
    return os.path.splitext(os.path.basename(fname))[0].split("_")[0]


def load_recordings(rec_dir):
    """Read every rec_*.npz (saved by the web UI: X[n,8], y[n]) as episodes."""
    eps = []
    for f in sorted(glob.glob(os.path.join(rec_dir, "*.npz"))):
        d = np.load(f)
        X, y = d["X"].astype(np.float32), d["y"].astype(np.int64)
        if len(X) >= 2:
            eps.append((os.path.basename(f), X, y))
    return eps


def episodes_from_recording(rec_dir, win=32, stride=4, fps=30,
                            eval_frac=0.25, base_seed=0):
    """Build a windowed train/eval dataset from recorded WebcamPoseSource clips,
    identical shape to synthetic_dataset (X[N,win,8], y[N]).

    Split discipline (no window leakage across train/eval):
      * group by person/session prefix (`ab01_*` etc.). Hold out whole groups.
      * if every file shares one prefix (default `rec_*` naming) -> split per file.
      * if there is only a single episode -> temporal split inside it (first
        (1-eval_frac) train, tail eval); adjacent windows still touch the seam,
        so prefer >=2 clips for a clean eval.
    """
    eps = load_recordings(rec_dir)
    if not eps:
        raise FileNotFoundError(f"no .npz recordings in {rec_dir}")
    groups = {}
    for fname, X, y in eps:
        groups.setdefault(_group_key(fname), []).append((fname, X, y))
    if len(groups) < 2:                                  # one prefix -> per-file
        groups = {fn: [(fn, X, y)] for fn, X, y in eps}
    keys = sorted(groups)
    out = {"train": ([], []), "eval": ([], [])}

    if len(keys) == 1:                                   # single episode/group
        for fname, X, y in groups[keys[0]]:
            cut = max(win, int(len(X) * (1 - eval_frac)))
            for split, a, b in (("train", 0, cut), ("eval", cut, len(X))):
                Xs, ys = _window(X[a:b], y[a:b], win, stride)
                out[split][0].extend(Xs); out[split][1].extend(ys)
    else:
        rng = np.random.default_rng(base_seed)
        order = list(keys); rng.shuffle(order)
        n_eval = max(1, int(round(len(order) * eval_frac)))
        eval_keys = set(order[:n_eval])
        for k in keys:
            split = "eval" if k in eval_keys else "train"
            for fname, X, y in groups[k]:
                Xs, ys = _window(X, y, win, stride)
                out[split][0].extend(Xs); out[split][1].extend(ys)

    n_groups = 1 if len(keys) == 1 else len(keys)
    return {s: (np.asarray(xs, np.float32).reshape(-1, win, N_FEATURES),
                np.asarray(ys, np.int64)) for s, (xs, ys) in out.items()} | {
        "win": win, "fps": fps, "n_features": N_FEATURES,
        "groups": keys, "n_groups": n_groups, "n_episodes": len(eps)}
