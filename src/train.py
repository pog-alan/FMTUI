"""Train Task-A baselines (GRU/LSTM/TCN), subject-independent split.

Split: held-out *subjects* for test (no subject appears in both train and
test) — the only honest protocol for a wearable that must work on a new user.
Standardization stats are fit on training windows only.
"""
import argparse, os, sys, time, json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
sys.path.insert(0, os.path.dirname(__file__))
import data, models
from metrics import accuracy_score, f1_score, confusion_matrix

CACHE = r"D:\cyberbone\data\windows_taskA.npz"


def load_split(test_frac_subjects=2, val_frac_subjects=1, seed=0):
    d = np.load(CACHE, allow_pickle=True)
    X, y, subj, sids = d["X"], d["y"], d["subject"], d["sids"]
    n_subj = len(sids)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_subj)
    test_s = set(order[:test_frac_subjects].tolist())
    val_s = set(order[test_frac_subjects:test_frac_subjects + val_frac_subjects].tolist())
    train_s = set(order[test_frac_subjects + val_frac_subjects:].tolist())
    if not train_s:                     # tiny-subject smoke test fallback
        train_s, val_s = test_s, test_s
        test_s = train_s
    masks = {k: np.isin(subj, list(v)) for k, v in
             [("train", train_s), ("val", val_s), ("test", test_s)]}
    mu, sd = data.standardize_fit(X[masks["train"]])
    out = {}
    for k, m in masks.items():
        out[k] = (data.standardize_apply(X[m], mu, sd).astype(np.float32), y[m])
    out["sids"] = sids
    out["split"] = {k: [sids[i] for i in sorted(v)]
                    for k, v in [("train", train_s), ("val", val_s), ("test", test_s)]}
    return out


def loaders(split, batch=128):
    def mk(key, shuffle):
        X, y = split[key]
        ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
        return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=0)
    return mk("train", True), mk("val", False), mk("test", False)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    ys, ps = [], []
    for xb, yb in loader:
        ps.append(model(xb).argmax(1).cpu().numpy())
        ys.append(yb.numpy())
    y = np.concatenate(ys); p = np.concatenate(ps)
    return (accuracy_score(y, p),
            f1_score(y, p, data.N_CLASSES, average="macro"),
            f1_score(y, p, data.N_CLASSES, average="weighted"), y, p)


def class_weights(y, n_cls):
    cnt = np.bincount(y, minlength=n_cls).astype(np.float64)
    w = cnt.sum() / (n_cls * np.maximum(cnt, 1))
    return torch.tensor(w, dtype=torch.float32)


def train_one(name, split, epochs=15, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    tr, va, te = loaders(split)
    c_in = split["train"][0].shape[-1]
    model = models.build(name, c_in, data.N_CLASSES)
    n_par = sum(p.numel() for p in model.parameters())
    w = class_weights(split["train"][1], data.N_CLASSES)
    lossfn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_val, best_state = -1, None
    for ep in range(epochs):
        model.train(); t0 = time.perf_counter()
        for xb, yb in tr:
            opt.zero_grad()
            lossfn(model(xb), yb).backward()
            opt.step()
        acc, mf1, wf1, *_ = evaluate(model, va)
        dt = time.perf_counter() - t0
        if mf1 > best_val:
            best_val = mf1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        print(f"  [{name}] ep{ep+1:02d} {dt:5.1f}s  val acc={acc:.3f} macroF1={mf1:.3f}")
    model.load_state_dict(best_state)
    acc, mf1, wf1, y, p = evaluate(model, te)
    cm = confusion_matrix(y, p, data.N_CLASSES)
    return {"model": name, "params": int(n_par), "test_acc": float(acc),
            "test_macroF1": float(mf1), "test_weightedF1": float(wf1),
            "confusion": cm.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["gru", "lstm", "tcn"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    split = load_split(seed=args.seed)
    print("split (subject-independent):", json.dumps(split["split"]))
    for k in ["train", "val", "test"]:
        print(f"  {k}: {split[k][0].shape[0]} windows")

    results = []
    for name in args.models:
        print(f"\n=== {name.upper()} ===")
        results.append(train_one(name, split, epochs=args.epochs, seed=args.seed))

    print("\n================ Task A baseline (subject-independent) ================")
    print(f"{'model':6s} {'params':>9s} {'test_acc':>9s} {'macroF1':>9s} {'wF1':>9s}")
    for r in results:
        print(f"{r['model']:6s} {r['params']:9d} {r['test_acc']:9.3f} "
              f"{r['test_macroF1']:9.3f} {r['test_weightedF1']:9.3f}")

    out = r"D:\cyberbone\results_taskA_baselines.json"
    with open(out, "w") as f:
        json.dump({"split": split["split"], "results": results}, f, indent=2)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
