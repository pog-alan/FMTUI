"""M2 deepening: firing-rate regularisation sweep + delta-threshold recovery.

Goal: push the SNN firing rate from ~33% toward <10% with a rate penalty while
holding accuracy (the honest H3 story), and recover delta-encoding accuracy by
lowering its event threshold. All on the same subject-independent split.
"""
import os, sys, json, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
import data
from train_snn import split_raw, train_snn, train_gru_ref

OUT = r"D:\cyberbone\results_taskA_deepen.json"
EPOCHS = 10
DECIMATE = 2

# (encoding, rate_lambda, target_rate, delta_k, label)
CONFIGS = [
    ("rate",  0.0,  0.08, 1.0, "rate λ=0 (M2 ref)"),
    ("rate",  2.0,  0.08, 1.0, "rate λ=2 target8%"),
    ("rate",  8.0,  0.08, 1.0, "rate λ=8 target8%"),
    ("delta", 0.0,  0.08, 0.5, "delta k=0.5"),
    ("delta", 0.0,  0.08, 0.25, "delta k=0.25"),
    ("delta", 2.0,  0.08, 0.25, "delta k=0.25 λ=2"),
]


def main():
    sp = split_raw(seed=0, decimate=DECIMATE)
    print("split:", json.dumps(sp["split"]), "| T =", sp["T"], flush=True)
    gref = train_gru_ref(sp, epochs=EPOCHS, seed=0)
    print(f"GRU-ref test macroF1={gref['test_macroF1']:.3f}\n", flush=True)

    results = [gref]
    for kind, lam, tgt, dk, label in CONFIGS:
        print(f"=== {label} ===", flush=True)
        t0 = time.perf_counter()
        r = train_snn(kind, sp, epochs=EPOCHS, seed=0,
                      rate_lambda=lam, target_rate=tgt, delta_k=dk)
        r["label"] = label
        results.append(r)
        print(f"  -> test macroF1={r['test_macroF1']:.3f} "
              f"rate={r['firing_rate']*100:.1f}% energy={r['energy_pJ']/1e3:.2f}nJ "
              f"({(time.perf_counter()-t0)/60:.1f}min)\n", flush=True)

    json.dump({"split": sp["split"], "T": sp["T"], "decimate": DECIMATE,
               "epochs": EPOCHS, "results": results}, open(OUT, "w"), indent=2)
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
