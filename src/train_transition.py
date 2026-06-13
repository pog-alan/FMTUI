"""H2: train anticipatory-labelled classifiers and measure transition lead time.

Configs:
  GRU/current   : no anticipation (horizon=0) -> natural lead/lag baseline
  GRU/anticip   : horizon=100ms -> does anticipatory training create lead?
  SNN/anticip   : SpikingGRU rate-encoded + firing-rate reg (the M2 winner)
"""
import argparse, os, sys, json, time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
import data, models
import encoding as enc
import transition as tr
from snn_models import SpikingGRU

FS_NATIVE = 1000


def build_split(decimate, seed=0, test_n=2, val_n=1):
    root = r"D:\cyberbone\data\enabl3s"
    sids = data.subject_ids(root)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(sids))
    roles = {}
    for i in order[:test_n]: roles[sids[i]] = "test"
    for i in order[test_n:test_n + val_n]: roles[sids[i]] = "val"
    for i in order[test_n + val_n:]: roles[sids[i]] = "train"
    recs = {"train": [], "val": [], "test": []}
    for sid in sids:
        rec = tr.decimate_record(data.load_subject(root, sid), decimate)
        recs[roles[sid]].append(rec)
    return recs, roles


def windows_from_recs(recs, win, stride, horizon):
    Xs, ys = [], []
    for rec in recs:
        Xw, yw = tr.make_windows(rec, win, stride, horizon)
        Xs.append(Xw); ys.append(yw)
    return np.concatenate(Xs), np.concatenate(ys)


def class_weights(y):
    cnt = np.bincount(y, minlength=data.N_CLASSES).astype(np.float64)
    return torch.tensor(cnt.sum() / (data.N_CLASSES * np.maximum(cnt, 1)), dtype=torch.float32)


def iter_batches(X, y, bs, shuffle, seed=0):
    idx = np.arange(len(X))
    if shuffle: np.random.default_rng(seed).shuffle(idx)
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        yield torch.from_numpy(X[j]), torch.from_numpy(y[j])


def train_gru(Xtr, ytr, stats, epochs, seed=0, hidden=128):
    torch.manual_seed(seed)
    model = models.GRUNet(Xtr.shape[-1], data.N_CLASSES, hidden=hidden)
    mu = torch.from_numpy(stats.mu); sd = torch.from_numpy(stats.sd)
    lossfn = nn.CrossEntropyLoss(weight=class_weights(ytr))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for ep in range(epochs):
        model.train(); t0 = time.perf_counter()
        for xb, yb in iter_batches(Xtr, ytr, 128, True, seed=ep):
            opt.zero_grad(); lossfn(model((xb - mu) / sd), yb).backward(); opt.step()
        print(f"    gru ep{ep+1:02d} {time.perf_counter()-t0:.0f}s", flush=True)
    model.eval()
    def predict(W):
        with torch.no_grad():
            outs = []
            for i in range(0, len(W), 512):
                xb = torch.from_numpy(W[i:i+512])
                outs.append(model((xb - mu) / sd).argmax(1).numpy())
        return np.concatenate(outs)
    return model, predict


def train_snn(Xtr, ytr, stats, epochs, seed=0, hidden=128, rate_lambda=8.0, target=0.08):
    torch.manual_seed(seed)
    c_in = enc.c_out("rate", Xtr.shape[-1])
    model = SpikingGRU(c_in, data.N_CLASSES, hidden=hidden)
    lossfn = nn.CrossEntropyLoss(weight=class_weights(ytr))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for ep in range(epochs):
        model.train(); t0 = time.perf_counter()
        for xb, yb in iter_batches(Xtr, ytr, 128, True, seed=ep):
            xe = enc.encode(xb, "rate", stats)
            opt.zero_grad()
            logits, _, rate = model(xe)
            loss = lossfn(logits, yb) + rate_lambda * torch.clamp(rate - target, min=0) ** 2
            loss.backward(); opt.step()
        print(f"    snn ep{ep+1:02d} {time.perf_counter()-t0:.0f}s", flush=True)
    model.eval()
    def predict(W):
        with torch.no_grad():
            outs = []
            for i in range(0, len(W), 256):
                xe = enc.encode(torch.from_numpy(W[i:i+256]), "rate", stats)
                logits, _, _ = model(xe)
                outs.append(logits.argmax(1).numpy())
        return np.concatenate(outs)
    return model, predict


def eval_sweep(predict, recs, win, ev_stride, fs, ks=(3, 5, 7)):
    """Collect dense raw predictions once, score at several debounce_k values."""
    raw = []
    for rec in recs:
        raw += tr.collect_raw(predict, rec, win, ev_stride)
    return {str(k): tr.score_raw(raw, win, ev_stride, fs, debounce_k=k) for k in ks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decimate", type=int, default=2)
    ap.add_argument("--win", type=int, default=125)
    ap.add_argument("--train_stride", type=int, default=50)
    ap.add_argument("--eval_stride", type=int, default=10)
    ap.add_argument("--horizon_ms", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=8)
    args = ap.parse_args()

    fs = FS_NATIVE / args.decimate
    H = int(args.horizon_ms * fs / 1000)
    print(f"fs={fs:.0f}Hz win={args.win}({args.win/fs*1000:.0f}ms) "
          f"horizon={args.horizon_ms}ms({H}smp) train_stride={args.train_stride} "
          f"eval_stride={args.eval_stride}({args.eval_stride/fs*1000:.0f}ms)", flush=True)

    recs, roles = build_split(args.decimate)
    print("roles:", {k: v for k, v in roles.items()}, flush=True)

    # training windows: current labels (main) and anticipatory (ablation)
    Xc, yc = windows_from_recs(recs["train"], args.win, args.train_stride, 0)
    Xa, ya = windows_from_recs(recs["train"], args.win, args.train_stride, H)
    stats = enc.EncStats(Xc)   # stats from raw windows (label-independent)
    print(f"train windows: current={len(Xc)} anticip={len(Xa)}", flush=True)

    results = {}
    print("\n[GRU/current] (main baseline)", flush=True)
    _, p = train_gru(Xc, yc, stats, args.epochs)
    results["GRU/current"] = eval_sweep(p, recs["test"], args.win, args.eval_stride, fs)
    print("[SNN/current] (energy-efficient)", flush=True)
    _, p = train_snn(Xc, yc, stats, args.epochs)
    results["SNN/current"] = eval_sweep(p, recs["test"], args.win, args.eval_stride, fs)
    print("[GRU/anticip] (ablation: does anticipatory labelling add lead?)", flush=True)
    _, p = train_gru(Xa, ya, stats, args.epochs)
    results["GRU/anticip"] = eval_sweep(p, recs["test"], args.win, args.eval_stride, fs)

    out = r"D:\cyberbone\results_taskA_h2.json"
    json.dump({"config": vars(args), "fs": fs, "horizon_samples": H,
               "test_subjects": [s for s, r in roles.items() if r == "test"],
               "results": results}, open(out, "w"), indent=2)
    print("\n==== H2 lead-time (test subjects, loco transitions; debounce sweep) ====", flush=True)
    for name, sweep in results.items():
        print(f"\n{name}:", flush=True)
        for k, v in sweep.items():
            print(f"  k={k} ({int(k)*args.eval_stride/fs*1000:.0f}ms): "
                  f"lead median={v['lead_ms_median']:+.0f}ms "
                  f"[{v['lead_ms_p25']:+.0f},{v['lead_ms_p75']:+.0f}] "
                  f"detect={v['detect_rate']:.2f} >=100ms={v['frac_lead_ge_100ms']:.2f} "
                  f"falsesw/min={v['false_switch_per_min']:.2f}", flush=True)
    print("\nsaved", out, flush=True)


if __name__ == "__main__":
    main()
