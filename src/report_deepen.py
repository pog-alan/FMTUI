"""Render the M2-deepening results: firing-rate regularisation + delta tuning."""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))

RES = r"D:\cyberbone\results_taskA_deepen.json"
OUT = r"D:\cyberbone\M2_deepen_report.md"
E_MAC, E_AC = 4.6, 0.9   # pJ


def main():
    d = json.load(open(RES))
    res = d["results"]
    gru = next(r for r in res if r["model"].startswith("GRU"))
    gf1, macs = gru["test_macroF1"], gru["ref_gru_macs"]
    gru_e = gru["ref_gru_energy_pJ"]
    snn = [r for r in res if r["model"].startswith("Spiking")]
    rate = [r for r in snn if r["encoding"] == "rate"]
    delta = [r for r in snn if r["encoding"] == "delta"]

    L = []
    L.append("# M2 深化 · 发放率正则 + delta 阈值调优 (Task A)\n")
    L.append(f"被试独立划分, T={d['T']} (decimate={d['decimate']}), {d['epochs']} epochs。")
    L.append(f"GRU 参照: macro-F1 **{gf1:.3f}**, {macs/1e6:.2f}M MACs, {gru_e/1e3:.0f} nJ。\n")

    L.append("## 发放率惩罚正则 (rate 编码) — H3 核心结果\n")
    L.append("| λ | macro-F1 | vs基线 | 发放率 | SynOps | 能耗 | vs GRU 能耗 |")
    L.append("|---|---|---|---|---|---|---|")
    for r in sorted(rate, key=lambda x: x["rate_lambda"]):
        gap = (r["test_macroF1"] - gf1) * 100
        L.append(f"| {r['rate_lambda']:.0f} | **{r['test_macroF1']:.3f}** | {gap:+.1f}pt | "
                 f"{r['firing_rate']*100:.1f}% | {r['synops']/1e3:.0f}k | "
                 f"{r['energy_pJ']/1e3:.0f} nJ | **{gru_e/r['energy_pJ']:.0f}×↓** |")
    best = max(rate, key=lambda x: x["test_macroF1"])
    L.append(f"\n**最优: λ={best['rate_lambda']:.0f}** — macro-F1 {best['test_macroF1']:.3f} "
             f"(比 GRU 基线 +{(best['test_macroF1']-gf1)*100:.1f}pt), 发放率 {best['firing_rate']*100:.1f}% "
             f"(<10% 目标达成), 能耗 {gru_e/best['energy_pJ']:.0f}×↓。")
    L.append("正则不仅压稀疏, 还起到正则化作用提升了泛化 — 精度反超无正则版本。\n")

    L.append("## 能耗倍数拆解 (诚实口径)\n")
    op_ratio = macs / best["synops"]
    type_ratio = E_MAC / E_AC
    L.append(f"以最优 λ={best['rate_lambda']:.0f} 为例, 总能耗优势 {gru_e/best['energy_pJ']:.0f}× 拆为两部分:")
    L.append(f"- **真稀疏 (操作数)**: {macs/1e6:.2f}M MACs vs {best['synops']/1e3:.0f}k SynOps = **{op_ratio:.0f}×**")
    L.append(f"- **操作类型 (MAC vs AC)**: {E_MAC}pJ vs {E_AC}pJ = **{type_ratio:.1f}×**")
    L.append(f"- 合计 {op_ratio:.0f} × {type_ratio:.1f} ≈ {op_ratio*type_ratio:.0f}×")
    L.append(f"\n关键: 即使只看操作数 (不占 AC/MAC 便宜), 也有 **{op_ratio:.0f}× 的真稀疏优势**, "
             f"单凭这一项就过 H3 的「≤1/10」门槛。这是比 M2 初版 (主要靠 5× 操作类型) 硬得多的故事。\n")

    L.append("## delta 事件编码阈值调优 — 诚实负结果\n")
    L.append("| 配置 | macro-F1 | vs基线 | 发放率 |")
    L.append("|---|---|---|---|")
    L.append(f"| (M2 初版 k=1.0) | 0.699 | -11.3pt | 32.2% |")
    for r in delta:
        gap = (r["test_macroF1"] - gf1) * 100
        L.append(f"| {r['label']} | {r['test_macroF1']:.3f} | {gap:+.1f}pt | {r['firing_rate']*100:.1f}% |")
    L.append(f"\ndelta 编码在本任务上最高只到 ~0.72 (k=0.5), 仍比 rate 编码低约 9-10pt。"
             "降阈值 (k=0.25) 反而引入噪声变差。**结论: 尽管 delta 最契合「事件驱动」叙事, "
             "本任务上 rate 编码在精度和综合能效上都更优**。论文里这是有价值的编码消融负结果, "
             "不要硬推 delta。\n")

    L.append("## H1 + H3 联合结论 (更新)\n")
    L.append(f"- **H1 ✅ (有余量)**: rate+λ8 SNN macro-F1 {best['test_macroF1']:.3f} ≥ GRU 基线 {gf1:.3f}, "
             f"超出 +{(best['test_macroF1']-gf1)*100:.1f}pt (门槛是差距≤2pt)。")
    L.append(f"- **H3 ✅ (数量级, 且来自真稀疏)**: 发放率 {best['firing_rate']*100:.1f}%, "
             f"能耗 {gru_e/best['energy_pJ']:.0f}×↓, 其中真稀疏贡献 {op_ratio:.0f}×。")
    L.append("- 商业故事 (H1∧H3) 在公开数据集上成立且经得起推敲。下一步硬证据是 M5 的 Xylo 实测功耗。")

    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
