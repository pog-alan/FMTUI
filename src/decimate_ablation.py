"""M2 time-step ablation: how far can the temporal resolution be cut?

Fixes the winning M2-deepen config (rate encoding, rate-hinge lambda=8) and
sweeps the temporal decimation, so T runs 250 -> 16. At each T we train a
matched-input dense GRU reference too, so the H1 accuracy gap and the H3 energy
ratio are both reported as a function of T.

Story: SynOps (energy) scale ~linearly with T, so cutting T is the cheapest
energy lever there is -- the question is where accuracy finally breaks.
All on the same subject-independent split / seed as M1 / M2.
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from train_snn import split_raw, train_snn, train_gru_ref

OUT = r"D:\cyberbone\results_taskA_decimate.json"
EPOCHS = 10
ENCODING = "rate"
RATE_LAMBDA = 8.0
TARGET_RATE = 0.08
DECIMATES = [1, 2, 4, 8, 16]          # T = 250, 125, 63, 32, 16


def main():
    results = []
    for dec in DECIMATES:
        sp = split_raw(seed=0, decimate=dec)
        T = sp["T"]
        print(f"\n########## decimate={dec}  T={T} ##########", flush=True)
        t0 = time.perf_counter()

        gref = train_gru_ref(sp, epochs=EPOCHS, seed=0)
        print(f"  GRU-ref test macroF1={gref['test_macroF1']:.3f}", flush=True)

        r = train_snn(ENCODING, sp, epochs=EPOCHS, seed=0,
                      rate_lambda=RATE_LAMBDA, target_rate=TARGET_RATE)
        gap = r["test_macroF1"] - gref["test_macroF1"]
        e_ratio = gref["ref_gru_energy_pJ"] / r["energy_pJ"]
        print(f"  SNN  test macroF1={r['test_macroF1']:.3f} "
              f"(vs GRU {gap:+.3f}) rate={r['firing_rate']*100:.1f}% "
              f"energy={r['energy_pJ']/1e3:.2f}nJ  {e_ratio:.0f}x vs GRU "
              f"[{(time.perf_counter()-t0)/60:.1f}min]", flush=True)

        results.append({
            "decimate": dec, "T": T,
            "gru_macroF1": gref["test_macroF1"], "gru_acc": gref["test_acc"],
            "snn_macroF1": r["test_macroF1"], "snn_acc": r["test_acc"],
            "h1_gap": gap,
            "firing_rate": r["firing_rate"],
            "snn_energy_pJ": r["energy_pJ"],
            "gru_energy_pJ": gref["ref_gru_energy_pJ"],
            "energy_ratio_vs_gru": e_ratio,
            "synops": r["synops"], "gru_macs": gref["ref_gru_macs"],
        })
        json.dump({"encoding": ENCODING, "rate_lambda": RATE_LAMBDA,
                   "target_rate": TARGET_RATE, "epochs": EPOCHS,
                   "results": results}, open(OUT, "w"), indent=2)

    print("\nsaved", OUT, flush=True)


if __name__ == "__main__":
    main()
