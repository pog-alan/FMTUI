"""M2: train Spiking GRU under 3 input encodings, measure H1 (accuracy) and
H3 (sparsity / SynOps / energy) on the same subject-independent split as M1.

A GRU reference is trained at the SAME temporal decimation so the H1 comparison
is on identical inputs (the M1 headline baseline runs at full T=250).
"""
import argparse, os, sys, time, json
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
import data, models
import encoding as enc
from snn_models import SpikingGRU, synops_and_rate, gru_macs
from metrics import accuracy_score, f1_score, confusion_matrix

CACHE = r"D:\cyberbone\data\windows_taskA.npz"
# energy per op (45nm, 32-bit; Horowitz ISSCC'14): MAC mult-add vs AC add
E_MAC, E_AC = 4.6e-12, 0.9e-12


def split_raw(seed=0, test_n=2, val_n=1, decimate=1):
    d = np.load(CACHE, allow_pickle=True)
    X, y, subj, sids = d["X"], d["y"], d["subject"], d["sids"]
    if decimate > 1:
        X = X[:, ::decimate, :]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(sids))
    test_s = set(order[:test_n].tolist())
    val_s = set(order[test_n:test_n + val_n].tolist())
    train_s = set(order[test_n + val_n:].tolist())
    m = {k: np.isin(subj, list(v)) for k, v in
         [("train", train_s), ("val", val_s), ("test", test_s)]}
    out = {k: (X[mask], y[mask]) for k, mask in m.items()}
    out["stats"] = enc.EncStats(out["train"][0])
    out["split"] = {k: [sids[i] for i in sorted(v)]
                    for k, v in [("train", train_s), ("val", val_s), ("test", test_s)]}
    out["T"] = X.shape[1]
    return out


def batches(X, y, bs, shuffle, seed=0):
    idx = np.arange(len(X))
    if shuffle:
        np.random.default_rng(seed).shuffle(idx)
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        yield torch.from_numpy(X[j]), torch.from_numpy(y[j])


def class_weights(y, n_cls):
    cnt = np.bincount(y, minlength=n_cls).astype(np.float64)
    return torch.tensor(cnt.sum() / (n_cls * np.maximum(cnt, 1)), dtype=torch.float32)


@torch.no_grad()
def eval_snn(model, sp, kind, bs=256, measure=False, delta_k=1.0):
    model.eval()
    Xte, yte = sp["test"] if measure else sp["val"]
    ys, ps = [], []
    syn_acc, rate_acc, nb = 0.0, 0.0, 0
    c_in = enc.c_out(kind, sp["train"][0].shape[-1])
    for xb, yb in batches(Xte, yte, bs, shuffle=False):
        xe = enc.encode(xb, kind, sp["stats"], delta_k=delta_k)
        logits, st, _ = model(xe)
        ps.append(logits.argmax(1).numpy()); ys.append(yb.numpy())
        if measure:
            syn, rate = synops_and_rate(st, c_in, model.hidden, model.n_cls)
            syn_acc += syn; rate_acc += rate; nb += 1
    y = np.concatenate(ys); p = np.concatenate(ps)
    acc = accuracy_score(y, p)
    mf1 = f1_score(y, p, data.N_CLASSES, "macro")
    res = {"acc": acc, "macroF1": mf1}
    if measure:
        res.update(synops=syn_acc / nb, firing_rate=rate_acc / nb, y=y, p=p)
    return res


def train_snn(kind, sp, epochs=12, lr=1e-3, hidden=128, seed=0,
              rate_lambda=0.0, target_rate=0.08, delta_k=1.0):
    torch.manual_seed(seed)
    c_in = enc.c_out(kind, sp["train"][0].shape[-1])
    model = SpikingGRU(c_in, data.N_CLASSES, hidden=hidden)
    n_par = sum(p.numel() for p in model.parameters())
    lossfn = nn.CrossEntropyLoss(weight=class_weights(sp["train"][1], data.N_CLASSES))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xtr, ytr = sp["train"]
    best, best_state = -1, None
    for ep in range(epochs):
        model.train(); t0 = time.perf_counter()
        for bi, (xb, yb) in enumerate(batches(Xtr, ytr, 128, True, seed=ep)):
            xe = enc.encode(xb, kind, sp["stats"], delta_k=delta_k)
            opt.zero_grad()
            logits, _, rate = model(xe)
            loss = lossfn(logits, yb)
            if rate_lambda > 0:                      # hinge: penalise rate above target
                loss = loss + rate_lambda * torch.clamp(rate - target_rate, min=0) ** 2
            loss.backward()
            opt.step()
        v = eval_snn(model, sp, kind)
        dt = time.perf_counter() - t0
        if v["macroF1"] > best:
            best = v["macroF1"]
            best_state = {k: val.clone() for k, val in model.state_dict().items()}
        print(f"  [snn:{kind} λ={rate_lambda}] ep{ep+1:02d} {dt:5.1f}s  "
              f"val acc={v['acc']:.3f} macroF1={v['macroF1']:.3f} rate={rate.item()*100:.1f}%",
              flush=True)
    model.load_state_dict(best_state)
    te = eval_snn(model, sp, kind, measure=True, delta_k=delta_k)
    macs = gru_macs(sp["train"][0].shape[-1], hidden, data.N_CLASSES, sp["T"])
    return {
        "model": f"SpikingGRU/{kind}", "encoding": kind,
        "rate_lambda": rate_lambda, "target_rate": target_rate, "delta_k": delta_k,
        "params": int(n_par),
        "test_acc": te["acc"], "test_macroF1": te["macroF1"],
        "synops": te["synops"], "firing_rate": te["firing_rate"],
        "energy_pJ": te["synops"] * E_AC * 1e12,
        "ref_gru_macs": macs, "ref_gru_energy_pJ": macs * E_MAC * 1e12,
        "confusion": confusion_matrix(te["y"], te["p"], data.N_CLASSES).tolist(),
    }


def train_gru_ref(sp, epochs=12, hidden=128, seed=0):
    """Dense GRU at the same decimation, for a matched-input H1 comparison."""
    torch.manual_seed(seed)
    c_in = sp["train"][0].shape[-1]
    model = models.GRUNet(c_in, data.N_CLASSES, hidden=hidden)
    st = enc.EncStats(sp["train"][0])  # z-score like direct
    mu = torch.from_numpy(st.mu); sd = torch.from_numpy(st.sd)
    def z(xb): return (xb - mu) / sd
    lossfn = nn.CrossEntropyLoss(weight=class_weights(sp["train"][1], data.N_CLASSES))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    Xtr, ytr = sp["train"]; best, best_state = -1, None
    for ep in range(epochs):
        model.train(); t0 = time.perf_counter()
        for xb, yb in batches(Xtr, ytr, 128, True, seed=ep):
            opt.zero_grad(); lossfn(model(z(xb)), yb).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            Xv, yv = sp["val"]; pv = []
            for xb, _ in batches(Xv, yv, 256, False):
                pv.append(model(z(xb)).argmax(1).numpy())
            mf1 = f1_score(yv, np.concatenate(pv), data.N_CLASSES, "macro")
        if mf1 > best: best, best_state = mf1, {k: v.clone() for k, v in model.state_dict().items()}
        print(f"  [gru-ref] ep{ep+1:02d} {time.perf_counter()-t0:5.1f}s val macroF1={mf1:.3f}", flush=True)
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        Xt, yt = sp["test"]; pt = []
        for xb, _ in batches(Xt, yt, 256, False):
            pt.append(model(z(xb)).argmax(1).numpy())
        p = np.concatenate(pt)
    macs = gru_macs(c_in, hidden, data.N_CLASSES, sp["T"])
    return {"model": "GRU-ref(dense)", "params": sum(p.numel() for p in model.parameters()),
            "test_acc": accuracy_score(yt, p), "test_macroF1": f1_score(yt, p, data.N_CLASSES, "macro"),
            "synops": None, "firing_rate": None, "energy_pJ": None,
            "ref_gru_macs": macs, "ref_gru_energy_pJ": macs * E_MAC * 1e12}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encodings", nargs="+", default=["direct", "rate", "delta"])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--decimate", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sp = split_raw(seed=args.seed, decimate=args.decimate)
    print("split:", json.dumps(sp["split"]), "| T =", sp["T"],
          f"(decimate={args.decimate})", flush=True)
    for k in ["train", "val", "test"]:
        print(f"  {k}: {len(sp[k][0])} windows", flush=True)

    results = []
    print("\n=== GRU reference (matched input) ===", flush=True)
    results.append(train_gru_ref(sp, epochs=args.epochs, seed=args.seed))
    for kind in args.encodings:
        print(f"\n=== SpikingGRU / {kind} ===", flush=True)
        results.append(train_snn(kind, sp, epochs=args.epochs, seed=args.seed))

    out = r"D:\cyberbone\results_taskA_snn.json"
    json.dump({"split": sp["split"], "T": sp["T"], "decimate": args.decimate,
               "results": results}, open(out, "w"), indent=2)
    print("\nsaved", out, flush=True)


if __name__ == "__main__":
    main()
