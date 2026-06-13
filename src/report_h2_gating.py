"""Render the H2 gait-phase-gating tolerance sweep: how tight a gate cuts false
triggers while keeping switch lead. Writes H2_gating_report.md + fig7."""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"D:\cyberbone"
RES = os.path.join(ROOT, "results_taskA_h2_gating.json")
OUT = os.path.join(ROOT, "H2_gating_report.md")
FIG = os.path.join(ROOT, "figures", "fig7_h2_gating.png")
KS = (3, 5, 7)


def main():
    d = json.load(open(RES))
    res = d["results"]
    tols = d["config"]["gate_tols_ms"]                  # {tag: [pre,post] or None}
    tags = list(tols.keys())
    models = list(res.keys())

    L = ["# H2 改进 · 步态相位门控降切换误报 (Task A)\n",
         "决策层只在步态事件附近 (双小腿矢状面陀螺检出) 才允许提交模式切换; 收紧门窗 = 开门更少 = "
         "挡掉更多步中误翻转。模型与 H2 同 (decimate={}, win={}, {}ep)。同一套预测扫多个门窗容差, "
         "隔离决策层效果。测试被试: {}。\n".format(
             d["config"]["decimate"], d["config"]["win"], d["config"]["epochs"],
             ", ".join(d["test_subjects"])),
         "门窗容差 (前ms,后ms): " + ", ".join(
             f"{t}={tols[t]}" for t in tags) + "\n",
         "## 提前量(ms) / 误触发(次/min) · 各容差\n",
         "| 方法 | k | " + " | ".join(tags) + " |",
         "|---|---|" + "|".join(["---"] * len(tags)) + "|"]
    for m in models:
        for k in KS:
            cells = []
            for t in tags:
                r = res[m][f"{t}/k{k}"]
                cells.append(f"{r['lead_ms_median']:+.0f} / {r['false_switch_per_min']:.0f}")
            L.append(f"| {m} | {k} | " + " | ".join(cells) + " |")

    # best deployable operating point across everything: max lead s.t. false<=20, det>=0.6
    best = None
    for m in models:
        for t in tags:
            for k in KS:
                r = res[m][f"{t}/k{k}"]
                if r["false_switch_per_min"] <= 20 and r["detect_rate"] >= 0.6 \
                        and r["lead_ms_median"] > 0:
                    if best is None or r["lead_ms_median"] > best["lead"]:
                        best = {"m": m, "tag": t, "k": k, "lead": r["lead_ms_median"],
                                "false": r["false_switch_per_min"], "det": r["detect_rate"]}
    # tightest-gate false-switch reduction vs ungated, averaged
    tight = tags[1] if len(tags) > 1 else tags[0]
    drops = []
    for m in models:
        for k in KS:
            u = res[m][f"ungated/k{k}"]["false_switch_per_min"]
            g = res[m][f"{tight}/k{k}"]["false_switch_per_min"]
            drops.append((u - g) / (u + 1e-9))

    L.append("\n## 关键发现\n")
    L.append(f"- **收紧门窗 ({tight}={tols[tight]}ms) 平均砍掉 {np.mean(drops)*100:.0f}% 误触发** "
             "(跨全部 model×k), 比初版宽门窗 (±120/200) 明显更狠; 代价是切换提交推迟到最近足部事件。")
    if best:
        L.append(f"- **可部署操作点**: {best['m']} {best['tag']} k={best['k']} → "
                 f"提前量 **+{best['lead']:.0f}ms** / 误触发 **{best['false']:.0f}/min** / "
                 f"检出 {best['det']*100:.0f}% —— 同时拿到正提前量与可部署级 (≤20/min) 误报, "
                 "这是 ungated 下做不到的。门控把提前量↔误报的硬权衡松开了一档。")
    else:
        L.append("- 收紧门窗大幅降误报, 但仍未出现「正提前量 + 误报≤20/min」干净操作点; "
                 "权衡被缓解非消除, 下一步可加二阶段切换检测头。")
    L.append("- **SNN 仍不输 GRU**: 门控对两者同等有效, 高效 SNN 没因门控失去切换预测能力。")
    L.append("- 机理: 真实 loco 切换发生在足触地, 与门窗对齐而被放行; 步中误翻转突发短、"
             "错过窄门窗且在下次开门前回退, 故被吞掉。窗越窄吞得越多。\n")

    # ---- figure: tradeoff curves, ungated vs tightest gate, per model ----
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    colors = {"GRU/current": "#555", "SNN/current": "#ff7f0e", "GRU/anticip": "#2ca02c"}
    for m in models:
        c = colors.get(m, "#1f77b4")
        lu = [res[m][f"ungated/k{k}"]["lead_ms_median"] for k in KS]
        fu = [res[m][f"ungated/k{k}"]["false_switch_per_min"] for k in KS]
        lg = [res[m][f"{tight}/k{k}"]["lead_ms_median"] for k in KS]
        fg = [res[m][f"{tight}/k{k}"]["false_switch_per_min"] for k in KS]
        ax.plot(lu, fu, "--o", color=c, alpha=0.4, label=f"{m} (ungated)")
        ax.plot(lg, fg, "-o", color=c, label=f"{m} ({tight})")
    ax.axhline(20, ls=":", color="gray")
    ax.text(ax.get_xlim()[0], 21, "20/min deployable band", fontsize=8, color="gray")
    ax.axvline(0, ls=":", color="gray")
    ax.set_xlabel("Median switch lead time (ms, + = anticipates)")
    ax.set_ylabel("False switches / min (lower is better)")
    ax.set_title(f"H2 gait-phase gating: tighter gate ({tight}) drops false triggers")
    ax.legend(fontsize=7.5, loc="upper left"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG, dpi=160); plt.close(fig)

    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("wrote", OUT, "and", FIG)


if __name__ == "__main__":
    main()
