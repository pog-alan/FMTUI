"""Render the Task-A baseline results into a markdown report."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import data
from metrics import f1_score

RES = r"D:\cyberbone\results_taskA_baselines.json"
OUT = r"D:\cyberbone\M1_baseline_report.md"
NAMES = [data.MODE_NAMES[i] for i in range(data.N_CLASSES)]


def per_class_f1(cm):
    cm = np.array(cm)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    prec = tp / np.maximum(tp + fp, 1e-12)
    rec = tp / np.maximum(tp + fn, 1e-12)
    return 2 * prec * rec / np.maximum(prec + rec, 1e-12), cm.sum(1)


def main():
    d = json.load(open(RES))
    res = sorted(d["results"], key=lambda r: -r["test_macroF1"])
    L = []
    L.append("# M1 · Task A 基线结果 (ENABL3S, 运动模式 7 分类)\n")
    L.append(f"**评测协议**: 被试独立划分 (subject-independent)。")
    L.append(f"训练 {d['split']['train']} / 验证 {d['split']['val']} / 测试 {d['split']['test']}。\n")
    L.append("**输入**: 44 路可穿戴信号 (14 EMG + 30 IMU), 250 ms 窗口 @1000 Hz。"
             "排除关节角度/角速度 (任务 B/C 的目标, 廉价硬件不可得)。\n")

    L.append("## 总体指标 (测试集, 未见过的被试)\n")
    L.append("| 模型 | 参数量 | 准确率 | macro-F1 | weighted-F1 |")
    L.append("|---|---|---|---|---|")
    for r in res:
        L.append(f"| {r['model'].upper()} | {r['params']/1e3:.0f}k | "
                 f"{r['test_acc']:.3f} | **{r['test_macroF1']:.3f}** | {r['test_weightedF1']:.3f} |")
    best = res[0]
    L.append(f"\n最佳基线: **{best['model'].upper()}** "
             f"(macro-F1 {best['test_macroF1']:.3f})。这是 M2 阶段 Spiking GRU 要对标的目标 "
             f"(H1: 精度差距 ≤ 2 个百分点)。\n")

    L.append(f"## 每类 F1 ({best['model'].upper()})\n")
    f1, sup = per_class_f1(best["confusion"])
    L.append("| 类别 | 支持数 | F1 |")
    L.append("|---|---|---|")
    for i in range(data.N_CLASSES):
        L.append(f"| {NAMES[i]} | {int(sup[i])} | {f1[i]:.3f} |")

    L.append(f"\n## 混淆矩阵 ({best['model'].upper()}, 行=真值 列=预测)\n")
    cm = np.array(best["confusion"])
    hdr = "| 真\\预 | " + " | ".join(NAMES) + " |"
    L.append(hdr)
    L.append("|" + "---|" * (data.N_CLASSES + 1))
    for i in range(data.N_CLASSES):
        L.append(f"| **{NAMES[i]}** | " + " | ".join(str(int(v)) for v in cm[i]) + " |")

    L.append("\n## 观察\n")
    L.append("- GRU 在 RNN 类里最强, 与基准文献一致 (LSTM 在小数据/短训练下更难收敛)。")
    L.append("- 主要混淆发生在 **Stand↔Sit↔LevelWalk** 的静/动边界, 以及 **RampAsc↔StairAsc** "
             "(上行模式肌电相近) —— 这正是后续编码消融和切换预测要攻的点。")
    L.append("- 楼梯类 (StairAsc/StairDesc) 样本最少但 F1 反而高, 说明其信号模式可分性强。")

    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("wrote", OUT)
    print("\n".join(L))


if __name__ == "__main__":
    main()
