"""Window every available subject once and cache to a single npz.

Run after new subjects finish downloading. Re-parsing the CSVs is the slow part;
windowing/standardizing is cheap, so models train off the cache.
"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import data

ROOT = r"D:\cyberbone\data\enabl3s"
OUT = r"D:\cyberbone\data\windows_taskA.npz"
WIN, STRIDE = 250, 125   # 250 ms window, 125 ms stride @ 1000 Hz


def main():
    sids = data.subject_ids(ROOT)
    print("subjects found:", sids)
    Xs, ys, subj = [], [], []
    for si, sid in enumerate(sids):
        t0 = time.perf_counter()
        rec = data.load_subject(ROOT, sid)
        Xw, yw = data.make_windows(rec, WIN, STRIDE, pure_only=True)
        Xs.append(Xw); ys.append(yw)
        subj.append(np.full(len(yw), si, np.int8))
        print(f"  {sid}: {Xw.shape[0]:6d} windows  ({time.perf_counter()-t0:.1f}s)")
    X = np.concatenate(Xs); y = np.concatenate(ys); s = np.concatenate(subj)
    np.savez_compressed(OUT, X=X, y=y, subject=s,
                        sids=np.array(sids), win=WIN, stride=STRIDE)
    print(f"saved {OUT}: X={X.shape} ({X.nbytes/1e9:.2f} GB in memory)")


if __name__ == "__main__":
    main()
