"""Render M2 SNN ablation results: H1 (accuracy) and H3 (sparsity/energy)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import data

RES = r"D:\cyberbone\results_taskA_snn.json"
OUT = r"D:\cyberbone\M2_snn_report.md"


def fmt_si(x):
    for u, d in [("G", 1e9), ("M", 1e6), ("k", 1e3)]:
        if x >= d:
            return f"{x/d:.2f}{u}"
    return f"{x:.0f}"


def main():
    d = json.load(open(RES))
    res = d["results"]
    gru = next(r for r in res if r["model"].startswith("GRU"))
    snns = [r for r in res if r["model"].startswith("Spiking")]
    gru_f1 = gru["test_macroF1"]
    macs = gru["ref_gru_macs"]
    gru_e = gru["ref_gru_energy_pJ"]

    L = []
    L.append("# M2 · Spiking GRU 编码消融 (Task A, ENABL3S 7 分类)\n")
    L.append(f"被试独立划分 (与 M1 相同)。时间下采样 decimate={d['decimate']} (T={d['T']})。")
    L.append("GRU 参照在相同输入上训练, 用于 H1 公平对比。\n")

    L.append("## H1 · 精度对比 (测试集)\n")
    L.append("| 模型 | 参数量 | 准确率 | macro-F1 | 与GRU参照差距 |")
    L.append("|---|---|---|---|---|")
    L.append(f"| {gru['model']} | {gru['params']/1e3:.0f}k | {gru['test_acc']:.3f} | "
             f"**{gru_f1:.3f}** | — |")
    for r in snns:
        gap = (r["test_macroF1"] - gru_f1) * 100
        flag = "✅" if gap >= -2 else "❌"
        L.append(f"| {r['model']} | {r['params']/1e3:.0f}k | {r['test_acc']:.3f} | "
                 f"**{r['test_macroF1']:.3f}** | {gap:+.1f} pt {flag} |")
    L.append(f"\nH1 判定: SNN macro-F1 与基线差距 ≤ 2 个百分点为通过 (✅)。\n")

    L.append("## H3 · 稀疏度与能耗 (每次推理, 测试集均值)\n")
    L.append(f"GRU 参照: **{fmt_si(macs)} MACs**, 能耗 ≈ {gru_e/1e3:.1f} nJ "
             f"(E_MAC=4.6pJ, 45nm 32-bit)\n")
    L.append("| SNN 编码 | 平均发放率 | SynOps/推理 | 能耗估算 | vs GRU 能耗 | SynOps/MACs |")
    L.append("|---|---|---|---|---|---|")
    for r in snns:
        kind = r["model"].split("/")[-1]
        syn = r["synops"]; e = r["energy_pJ"]
        L.append(f"| {kind} | {r['firing_rate']*100:.2f}% | {fmt_si(syn)} | "
                 f"{e/1e3:.2f} nJ | **{gru_e/e:.1f}×↓** | {syn/macs*100:.1f}% |")
    L.append(f"\n能耗按 SynOps×E_AC(0.9pJ) vs MACs×E_MAC(4.6pJ) 估算 (同 45nm 工艺)。")
    L.append("H3 判定: 能耗 ≤ 基线 1/10 (即 ≥10× 下降) 为通过。注意 'direct' 编码首层为稠密模拟输入, "
             "事件驱动优势主要体现在 'delta'/'rate' 的脉冲输入上。\n")

    best = max(snns, key=lambda r: r["test_macroF1"])
    L.append("## 小结\n")
    L.append(f"- 精度最佳编码: **{best['model'].split('/')[-1]}** (macro-F1 {best['test_macroF1']:.3f})。")
    sparsest = min(snns, key=lambda r: r["firing_rate"])
    L.append(f"- 最稀疏编码: **{sparsest['model'].split('/')[-1]}** "
             f"(发放率 {sparsest['firing_rate']*100:.2f}%, 能耗下降 {gru_e/sparsest['energy_pJ']:.0f}×)。")
    L.append("- delta 事件编码契合「事件驱动」叙事; rate 编码精度通常更稳。"
             "二者权衡是后续 M2 深化(稀疏度正则、不同时间步)的核心。")

    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
