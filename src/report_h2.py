"""Render H2 transition-prediction results: lead-time vs false-trigger tradeoff."""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))

RES = r"D:\cyberbone\results_taskA_h2.json"
OUT = r"D:\cyberbone\H2_transition_report.md"


def main():
    d = json.load(open(RES))
    cfg = d["config"]; fs = d["fs"]
    res = d["results"]
    es = cfg["eval_stride"]

    def kms(k):  # debounce latency in ms
        return int(k) * es / fs * 1000

    L = []
    L.append("# H2 · 模式切换提前预测 (Task A, ENABL3S)\n")
    L.append(f"被试独立, 测试集 {d['test_subjects']}, 仅统计运动切换 (LevelWalk↔楼梯/坡道, "
             f"n={res['GRU/current']['3']['n_trans']} 次)。")
    L.append(f"窗口 {cfg['win']}smp ({cfg['win']/fs*1000:.0f}ms), 密集推理步长 {es}smp "
             f"({es/fs*1000:.0f}ms)。预判标签 horizon={cfg['horizon_ms']}ms。\n")
    L.append("**提前量 (lead)** = 真实切换点之前多久, 去抖后的决策流锁定新模式 (正=提前)。")
    L.append("**去抖 k** = 连续 k 个窗口一致才切换 (滞回); k 越大越稳但决策延迟越高, 吃掉提前量。")
    L.append("**误触发** = 稳态运动段里不该发生的模式切换次数/分钟。\n")

    for name in ["GRU/current", "SNN/current", "GRU/anticip"]:
        sw = res[name]
        L.append(f"## {name}\n")
        L.append("| 去抖k(延迟) | 中位提前量 | IQR | ≥100ms占比 | 检出率 | 误触发/min |")
        L.append("|---|---|---|---|---|---|")
        for k in ["3", "5", "7"]:
            v = sw[k]
            L.append(f"| k={k} ({kms(k):.0f}ms) | **{v['lead_ms_median']:+.0f}ms** | "
                     f"[{v['lead_ms_p25']:+.0f},{v['lead_ms_p75']:+.0f}] | "
                     f"{v['frac_lead_ge_100ms']*100:.0f}% | {v['detect_rate']*100:.0f}% | "
                     f"{v['false_switch_per_min']:.0f} |")
        L.append("")

    L.append("## 关键发现\n")
    L.append("1. **预判式标签确实有效** (充分训练后)。GRU/anticip 在 k=3 下中位提前量 "
             f"{res['GRU/anticip']['3']['lead_ms_median']:+.0f}ms, 显著高于 GRU/current "
             f"{res['GRU/current']['3']['lead_ms_median']:+.0f}ms。"
             "(注: 早期欠训练的冒烟测试曾误判其无效, 充分训练后结论反转。)")
    L.append(f"2. **SNN 不输 GRU**。SNN/current k=3 中位提前量 "
             f"{res['SNN/current']['3']['lead_ms_median']:+.0f}ms 反而略高于 GRU/current "
             f"{res['GRU/current']['3']['lead_ms_median']:+.0f}ms (脉冲膜电位积分自带时序惯性)。"
             "**H1+H3 的高效 SNN 没有牺牲切换预测能力**, 这点对项目很关键。")
    L.append("3. **提前量↔误触发是硬权衡**。同一模型 k 从 3→7, 中位提前量从正变负, "
             "误触发从 ~60/min 降到 ~20/min。无法同时拿到大提前量和低误报。\n")

    L.append("## H2 判定 (诚实)\n")
    best = res["GRU/anticip"]["3"]
    L.append(f"判据: 切换预测提前 ≥100ms 且误报可控。**结论: 部分达成, 但未干净通过。**")
    L.append(f"- 能拿到中位提前量 ≥100ms (GRU/anticip k=3: {best['lead_ms_median']:+.0f}ms), "
             f"但此操作点误触发高达 {best['false_switch_per_min']:.0f}/min, 不可部署。")
    L.append("- 把误触发压到可用区间 (k=7, ~20/min) 时, 中位提前量退回 ~0 或负。")
    L.append("- 且只有约一半切换 (≥100ms占比 ~40-50%) 能拿到 100ms 提前, IQR 很宽——很多切换其实是滞后的。\n")
    L.append("**这是有价值的诚实结果**: 单纯逐窗分类 + 去抖不足以同时满足提前量和低误报。")
    L.append("符合方案 8 节风险预案。下一步要素 (未来工作):")
    L.append("- **步态相位门控**: 只在特定步态事件 (heel-strike/toe-off) 允许模式切换, 可大幅砍误触发 (现在的误报很多来自步内 RampAsc↔StairAsc 抖动)。")
    L.append("- 显式切换检测头 (二阶段: 先检测'即将切换'再分类目标模式)。")
    L.append("- 更长时序上下文 / 真实自采数据上复验 (M4)。\n")
    L.append("注: 误触发指标按'稳态段任意非真值切换'统计, 偏严格; 实际部署的相位门控会显著改善。")

    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
