"""Train the vision-native SpikingGRU predictor (fills the predictor slot).

Reuses the project SpikingGRU (snn_models.py) on windows of kinematic features.
Direct encoding (signed joint angles -> analog into the first layer; rate coding
would drop sign) + the firing-rate hinge penalty for sparsity, mirroring M2.

NOTE: trained on SyntheticGaitSource data (randomised walkers, walker-disjoint
train/eval). This is a placeholder that makes the closed loop run on a real
trained net; swap in recorded WebcamPoseSource clips via dataset.py for the real
thing. Eval accuracy here measures generalisation across synthetic walkers only.
"""
import os, sys, time, argparse
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from vision_exo.dataset import synthetic_dataset, episodes_from_recording
from vision_exo.features import N_FEATURES
from snn_models import SpikingGRU
from metrics import accuracy_score, f1_score

OUT = r"D:\cyberbone\data\vision_snn.pt"
N_CLS, HIDDEN, WIN, EPOCHS = 7, 64, 32, 15
RATE_LAMBDA, TARGET = 2.0, 0.10


def build_dataset(recordings, mix_synthetic, n_walkers=28):
    """Real-first, synthetic-fallback. With --recordings: train on recorded clips
    (eval stays on held-out REAL groups for an honest number); --mix-synthetic
    appends synthetic walkers to the TRAIN set as augmentation when real data is
    scarce. Without --recordings: synthetic only (the placeholder regime)."""
    if not recordings:
        print("data: synthetic only", flush=True)
        return synthetic_dataset(n_walkers=n_walkers, secs=24, fps=30, win=WIN, stride=4)
    if not os.path.isdir(recordings) or not glob_has_npz(recordings):
        print(f"data: --recordings '{recordings}' has no .npz -> falling back to synthetic",
              flush=True)
        return synthetic_dataset(n_walkers=n_walkers, secs=24, fps=30, win=WIN, stride=4)
    ds = episodes_from_recording(recordings, win=WIN, stride=4, fps=30)
    print(f"data: {ds['n_episodes']} recorded clips, {ds['n_groups']} group(s) "
          f"{ds['groups']}", flush=True)
    if mix_synthetic:
        syn = synthetic_dataset(n_walkers=n_walkers, secs=24, fps=30, win=WIN, stride=4)
        Xr, yr = ds["train"]; Xs, ys = syn["train"]
        ds["train"] = (np.concatenate([Xr, Xs]), np.concatenate([yr, ys]))
        print(f"data: + {len(Xs)} synthetic train windows (augmentation); "
              f"eval stays real-only", flush=True)
    return ds


def glob_has_npz(d):
    import glob
    return bool(glob.glob(os.path.join(d, "*.npz")))


def batches(X, y, bs, shuffle, seed=0):
    idx = np.arange(len(X))
    if shuffle:
        np.random.default_rng(seed).shuffle(idx)
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        yield torch.from_numpy(X[j]), torch.from_numpy(y[j])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recordings", default=None,
                    help="dir of rec_*.npz from the web UI; real-first training")
    ap.add_argument("--mix-synthetic", action="store_true",
                    help="augment the recorded TRAIN set with synthetic walkers")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    ds = build_dataset(args.recordings, args.mix_synthetic)
    Xtr, ytr = ds["train"]; Xev, yev = ds["eval"]
    if len(Xtr) == 0:
        raise SystemExit("no training windows -- record longer clips (>= win frames)")
    if len(Xev) == 0:
        print("WARNING: eval set empty (single short clip) -- reporting train acc only",
              flush=True)
        Xev, yev = Xtr, ytr
    print(f"train {Xtr.shape} eval {Xev.shape} "
          f"modes={sorted(set(ytr.tolist()))}", flush=True)

    mu = Xtr.reshape(-1, N_FEATURES).mean(0)
    sd = Xtr.reshape(-1, N_FEATURES).std(0) + 1e-6
    muT, sdT = torch.tensor(mu), torch.tensor(sd)

    torch.manual_seed(0)
    model = SpikingGRU(N_FEATURES, N_CLS, hidden=HIDDEN)
    cnt = np.bincount(ytr, minlength=N_CLS).astype(np.float64)
    w = torch.tensor(cnt.sum() / (N_CLS * np.maximum(cnt, 1)), dtype=torch.float32)
    lossfn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    best, best_state = -1.0, None
    for ep in range(args.epochs):
        model.train(); t0 = time.perf_counter()
        for xb, yb in batches(Xtr, ytr, 128, True, seed=ep):
            xe = (xb - muT) / sdT
            opt.zero_grad()
            logits, _, rate = model(xe)
            loss = lossfn(logits, yb) + RATE_LAMBDA * torch.clamp(rate - TARGET, min=0) ** 2
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            ps = []
            for xb, _ in batches(Xev, yev, 256, False):
                logits, _, _ = model((xb - muT) / sdT)
                ps.append(logits.argmax(1).numpy())
            p = np.concatenate(ps)
        acc = accuracy_score(yev, p); mf1 = f1_score(yev, p, N_CLS, "macro")
        if mf1 > best:
            best, best_state = mf1, {k: v.clone() for k, v in model.state_dict().items()}
        print(f"  ep{ep+1:02d} {time.perf_counter()-t0:4.1f}s eval acc={acc:.3f} "
              f"macroF1={mf1:.3f} rate={rate.item()*100:.1f}%", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"state": best_state, "mu": mu, "sd": sd, "win": WIN,
                "hidden": HIDDEN, "n_cls": N_CLS, "eval_macroF1": best,
                "trained_on": "recordings" if args.recordings else "synthetic"}, args.out)
    print(f"\nsaved {args.out}  best eval macro-F1={best:.3f}", flush=True)


if __name__ == "__main__":
    main()
