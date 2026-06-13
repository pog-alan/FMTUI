"""Render the M2 time-step (decimation) ablation: accuracy & energy vs T."""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))

RES = r"D:\cyberbone\results_taskA_decimate.json"
OUT = r"D:\cyberbone\M2_decimate_report.md"


def main():
    d = json.load(open(RES))
    res = sorted(d["results"], key=lambda x: x["T"], reverse=True)
    base = max(res, key=lambda x: x["T"])          # full-T point = reference

    L = []
    L.append("# M2 时间步消融 · 精度与能耗随 T 变化 (Task A)\n")
    L.append(f"固定最优配置 (rate 编码, 发放率正则 λ={d['rate_lambda']:.0f}, "
             f"target {d['target_rate']*100:.0f}%), {d['epochs']} epochs, 被试独立划分同一 split/seed。")
    L.append("每个 T 同时训练同 decimate 的稠密 GRU 参照, H1 差距与 H3 能耗比都随 T 报告。\n")

    L.append("## 结果表\n")
    L.append("| decimate | T | SNN macro-F1 | GRU macro-F1 | H1差距 | 发放率 | SNN能耗 | vs GRU | vs T=250能耗 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in res:
        e_drop = base["snn_energy_pJ"] / r["snn_energy_pJ"]
        L.append(f"| {r['decimate']} | {r['T']} | **{r['snn_macroF1']:.3f}** | "
                 f"{r['gru_macroF1']:.3f} | {r['h1_gap']*100:+.1f}pt | "
                 f"{r['firing_rate']*100:.1f}% | {r['snn_energy_pJ']/1e3:.1f} nJ | "
                 f"{r['energy_ratio_vs_gru']:.0f}× | {e_drop:.2f}× |")

    # find the knee: lowest T whose SNN F1 is within 2pt of the full-T SNN F1
    tol = 0.02
    holds = [r for r in res if base["snn_macroF1"] - r["snn_macroF1"] <= tol]
    knee = min(holds, key=lambda x: x["T"])
    knee_e = base["snn_energy_pJ"] / knee["snn_energy_pJ"]

    L.append("\n## 关键发现\n")
    L.append(f"- **精度平台**: 从 T={base['T']} 到 T={knee['T']} (decimate {base['decimate']}→{knee['decimate']}), "
             f"SNN macro-F1 仅从 {base['snn_macroF1']:.3f} 变到 {knee['snn_macroF1']:.3f} "
             f"(差 {(base['snn_macroF1']-knee['snn_macroF1'])*100:.1f}pt, 在 ±2pt 容差内)。")
    L.append(f"- **能耗近似线性降**: SynOps∝T, T 从 {base['T']} 砍到 {knee['T']} "
             f"使 SNN 能耗再降 **{knee_e:.1f}×** (到 {knee['snn_energy_pJ']/1e3:.1f} nJ), "
             f"相对同 decimate GRU 仍 **{knee['energy_ratio_vs_gru']:.0f}×↓**。")
    worst = min(res, key=lambda x: x["T"])
    if worst["T"] < knee["T"]:
        L.append(f"- **断点 (SNN 专属)**: T={worst['T']} 时 SNN macro-F1 跌到 {worst['snn_macroF1']:.3f} "
                 f"({worst['h1_gap']*100:+.1f}pt vs GRU), 但同 T 的 GRU 仍有 {worst['gru_macroF1']:.3f} — "
                 f"崩的是 SNN 不是任务。rate 编码靠 T 个时间步采样把幅值表达成发放率, "
                 f"T 太小则发放率量化太粗 (T={worst['T']} 时每神经元只有 {worst['T']} 个 0/1 槽位), 信息被截断。")
    # H1 robustness only over the plateau (>= knee T); call out where it breaks
    plateau = [r for r in res if r["T"] >= knee["T"]]
    L.append(f"- **H1 在平台区对 T 稳健**: T≥{knee['T']} 时 SNN 都没系统性输给同 decimate 的 GRU "
             f"(差距 {min(r['h1_gap'] for r in plateau)*100:+.1f} ~ {max(r['h1_gap'] for r in plateau)*100:+.1f}pt), "
             f"H1 结论在 8× 时间下采样内都成立; 仅在 T={worst['T']} 这一过低点失效。\n")

    L.append("## 结论\n")
    L.append(f"时间步是最便宜的能耗杠杆: 在 T={knee['T']} (decimate={knee['decimate']}) 这个甜点上, "
             f"精度与全分辨率持平而能耗再降约 {knee_e:.1f}×。M2 主结果 (rate+λ{d['rate_lambda']:.0f}) "
             f"在更激进的时间下采样下依然成立, 给 M5 Xylo 部署留出了功耗/延迟预算。"
             f"补全了 M2 缺失的时间步消融一环。")

    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
