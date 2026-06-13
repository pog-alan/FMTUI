"""Consolidate M1 + M2 + time-step ablation + H2 into publication figures.

Reads the five results_taskA_*.json files and writes paper-ready PNGs to
D:\\cyberbone\\figures plus a consolidated RESULTS_TABLES.md. English labels
throughout (paper-facing, and avoids CJK font issues in matplotlib).
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"D:\cyberbone"
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"figure.dpi": 160, "savefig.dpi": 160, "font.size": 11,
                     "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True})

CLASSES = ["Sit", "LW", "RA", "RD", "SA", "SD", "Stand"]   # ENABL3S mode order
E_MAC, E_AC = 4.6e-12, 0.9e-12


def load(name):
    return json.load(open(os.path.join(ROOT, f"results_taskA_{name}.json")))


def save(fig, name):
    p = os.path.join(FIG, name)
    fig.tight_layout(); fig.savefig(p); plt.close(fig)
    print("wrote", p)


# ---------------------------------------------------------------- Fig 1: Pareto
def fig_pareto(snn, deepen):
    sres = {r["model"]: r for r in snn["results"]}
    dres = {r.get("label", r["model"]): r for r in deepen["results"]}
    gru = sres["GRU-ref(dense)"]
    pts = [  # (label, energy_nJ, F1, marker, color)
        ("GRU (dense, FP)", gru["ref_gru_energy_pJ"]/1e3, gru["test_macroF1"], "s", "#555"),
        ("SNN direct",  sres["SpikingGRU/direct"]["energy_pJ"]/1e3, sres["SpikingGRU/direct"]["test_macroF1"], "o", "#1f77b4"),
        ("SNN rate (λ=0)", sres["SpikingGRU/rate"]["energy_pJ"]/1e3, sres["SpikingGRU/rate"]["test_macroF1"], "o", "#2ca02c"),
        ("SNN delta", sres["SpikingGRU/delta"]["energy_pJ"]/1e3, sres["SpikingGRU/delta"]["test_macroF1"], "o", "#d62728"),
        ("SNN rate (λ=8)", dres["rate λ=8 target8%"]["energy_pJ"]/1e3, dres["rate λ=8 target8%"]["test_macroF1"], "*", "#ff7f0e"),
    ]
    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    ax.set_xscale("log"); ax.set_xlim(180, 70000); ax.set_ylim(0.68, 0.845)
    for lbl, e, f, m, c in pts:
        ax.scatter(e, f, s=320 if m == "*" else 95, marker=m, color=c, zorder=3,
                   edgecolor="k", linewidth=0.7, label=lbl)
    best = pts[-1]
    ax.annotate("best operating point\n(low energy + top accuracy)", (best[1], best[2]),
                textcoords="offset points", xytext=(20, -2), fontsize=9, va="center",
                arrowprops=dict(arrowstyle="->", color="#ff7f0e"))
    # 119x arrow between GRU and best SNN
    ax.annotate("", xy=(best[1]*1.1, 0.792), xytext=(gru["ref_gru_energy_pJ"]/1e3*0.9, 0.792),
                arrowprops=dict(arrowstyle="<->", color="gray"))
    ax.text(np.sqrt(best[1]*gru["ref_gru_energy_pJ"]/1e3), 0.797,
            f"{gru['ref_gru_energy_pJ']/dres['rate λ=8 target8%']['energy_pJ']:.0f}× energy",
            ha="center", fontsize=9.5, color="gray")
    ax.set_xlabel("Energy per inference (nJ, 45nm est.)  —  lower is better")
    ax.set_ylabel("Test macro-F1")
    ax.set_title("H1∧H3: accuracy vs energy (subject-independent, Task A)")
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.95)
    save(fig, "fig1_pareto_h1h3.png")


# ------------------------------------------------- Fig 2: rate regularisation
def fig_rate_reg(deepen):
    rate = sorted([r for r in deepen["results"] if r.get("encoding") == "rate"],
                  key=lambda x: x["rate_lambda"])
    lam = [r["rate_lambda"] for r in rate]
    f1 = [r["test_macroF1"] for r in rate]
    fr = [r["firing_rate"]*100 for r in rate]
    gru = next(r for r in deepen["results"] if r["model"].startswith("GRU"))
    x = np.arange(len(lam))
    fig, ax1 = plt.subplots(figsize=(6.2, 4.4))
    ax1.bar(x-0.2, f1, 0.4, color="#ff7f0e", label="macro-F1")
    ax1.axhline(gru["test_macroF1"], ls="--", color="#555", lw=1.2, label="GRU baseline")
    ax1.set_ylim(0.75, 0.86); ax1.set_ylabel("Test macro-F1")
    ax1.set_xticks(x); ax1.set_xticklabels([f"λ={int(v)}" for v in lam])
    ax1.set_xlabel("Firing-rate hinge penalty weight")
    ax2 = ax1.twinx(); ax2.grid(False)
    ax2.bar(x+0.2, fr, 0.4, color="#1f77b4", alpha=0.8, label="firing rate")
    ax2.axhline(10, ls=":", color="#1f77b4", lw=1.2)
    ax2.set_ylim(0, 40); ax2.set_ylabel("Mean firing rate (%)", color="#1f77b4")
    ax2.tick_params(axis="y", colors="#1f77b4")
    ax2.text(len(lam)-1, 11, "10% target", color="#1f77b4", fontsize=8, ha="right")
    for xi, v in zip(x, f1): ax1.text(xi-0.2, v+0.002, f"{v:.3f}", ha="center", fontsize=8)
    for xi, v in zip(x, fr): ax2.text(xi+0.2, v+0.6, f"{v:.0f}%", ha="center", fontsize=8, color="#1f77b4")
    ax1.set_title("H3: rate penalty drives sparsity while accuracy holds")
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1+h2, l1+l2, loc="upper center", bbox_to_anchor=(0.5, -0.13),
               fontsize=8.5, ncol=3, frameon=False)
    save(fig, "fig2_rate_regularisation.png")


# ------------------------------------------------- Fig 3: encoding comparison
def fig_encoding(snn, deepen):
    sres = {r["model"]: r for r in snn["results"]}
    gf1 = sres["GRU-ref(dense)"]["test_macroF1"]
    dres = {r.get("label"): r for r in deepen["results"]}
    bars = [
        ("direct", sres["SpikingGRU/direct"]["test_macroF1"], "#1f77b4"),
        ("rate (λ=0)", sres["SpikingGRU/rate"]["test_macroF1"], "#2ca02c"),
        ("rate (λ=8)", dres["rate λ=8 target8%"]["test_macroF1"], "#ff7f0e"),
        ("delta (k=1)", sres["SpikingGRU/delta"]["test_macroF1"], "#d62728"),
        ("delta (k=0.5)", dres["delta k=0.5"]["test_macroF1"], "#9467bd"),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    x = np.arange(len(bars))
    ax.bar(x, [b[1] for b in bars], color=[b[2] for b in bars], edgecolor="k", linewidth=0.5)
    ax.axhline(gf1, ls="--", color="#555", lw=1.2)
    ax.text(len(bars)-0.5, gf1+0.004, f"GRU ref {gf1:.3f}", ha="right", fontsize=9, color="#555")
    for xi, b in zip(x, bars): ax.text(xi, b[1]+0.004, f"{b[1]:.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([b[0] for b in bars])
    ax.set_ylim(0.6, 0.86); ax.set_ylabel("Test macro-F1")
    ax.set_title("Input-encoding ablation: rate wins, delta lags (honest)")
    save(fig, "fig3_encoding_ablation.png")


# ------------------------------------------------- Fig 4: time-step ablation
def fig_timestep(dec):
    r = sorted(dec["results"], key=lambda x: x["T"])
    T = [x["T"] for x in r]
    sf1 = [x["snn_macroF1"] for x in r]
    gf1 = [x["gru_macroF1"] for x in r]
    en = [x["snn_energy_pJ"]/1e3 for x in r]
    fig, ax1 = plt.subplots(figsize=(6.6, 4.4))
    ax1.plot(T, sf1, "-o", color="#ff7f0e", label="SNN rate (λ=8)", zorder=3)
    ax1.plot(T, gf1, "-s", color="#555", label="GRU ref (matched T)", zorder=3)
    ax1.set_xlabel("Time steps T (window decimation)")
    ax1.set_ylabel("Test macro-F1"); ax1.set_ylim(0.72, 0.86)
    ax1.axvspan(28, 270, color="#2ca02c", alpha=0.07)
    ax1.annotate("accuracy plateau (T≥32)", (90, 0.733), fontsize=9, color="#2ca02c")
    ax1.annotate("SNN-specific break\n(rate code under-sampled)", (16, 0.752),
                 textcoords="offset points", xytext=(14, 6), fontsize=8.5, color="#d62728")
    ax2 = ax1.twinx(); ax2.grid(False)
    ax2.plot(T, en, "--^", color="#1f77b4", alpha=0.8, label="SNN energy")
    ax2.set_ylabel("SNN energy / inference (nJ)", color="#1f77b4")
    ax2.tick_params(axis="y", colors="#1f77b4")
    ax1.set_title("Time-step ablation: T is the cheapest energy lever")
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1+h2, l1+l2, loc="lower right", fontsize=8.5)
    save(fig, "fig4_timestep_ablation.png")


# ------------------------------------------------- Fig 5: H2 tradeoff
def fig_h2(h2):
    res = h2["results"]
    styles = {"GRU/current": ("-s", "#555"), "SNN/current": ("-o", "#ff7f0e"),
              "GRU/anticip": ("-^", "#2ca02c")}
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for method, (st, c) in styles.items():
        ks = sorted(res[method], key=int)
        lead = [res[method][k]["lead_ms_median"] for k in ks]
        fp = [res[method][k]["false_switch_per_min"] for k in ks]
        ax.plot(lead, fp, st, color=c, label=method, zorder=3)
        for k, x, y in zip(ks, lead, fp):
            ax.annotate(f"k={k}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7.5, color=c)
    ax.axvline(100, ls=":", color="gray"); ax.text(103, ax.get_ylim()[1]*0.95, "100ms lead", fontsize=8, color="gray")
    ax.set_xlabel("Median switch lead time (ms, + = anticipates)")
    ax.set_ylabel("False switches / min (lower is better)")
    ax.set_title("H2: lead-time ↔ false-trigger trade-off (370 transitions)")
    ax.legend(loc="upper left", fontsize=9)
    save(fig, "fig5_h2_tradeoff.png")


# ------------------------------------------------- Fig 6: confusion (best SNN)
def fig_confusion(deepen):
    best = next(r for r in deepen["results"] if r.get("label") == "rate λ=8 target8%")
    C = np.array(best["confusion"], float)
    Cn = C / C.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    im = ax.imshow(Cn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(7)); ax.set_yticks(range(7))
    ax.set_xticklabels(CLASSES); ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    for i in range(7):
        for j in range(7):
            if Cn[i, j] > 0.005:
                ax.text(j, i, f"{Cn[i,j]*100:.0f}", ha="center", va="center",
                        fontsize=8, color="white" if Cn[i, j] > 0.5 else "black")
    ax.set_title(f"Best SNN (rate λ=8) confusion, row-normalised %\nmacro-F1 {best['test_macroF1']:.3f}")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    save(fig, "fig6_confusion_bestsnn.png")


# ------------------------------------------------- consolidated tables
def write_tables(base, snn, deepen, dec, h2):
    sres = {r["model"]: r for r in snn["results"]}
    dres = {r.get("label", r["model"]): r for r in deepen["results"]}
    gru_e = sres["GRU-ref(dense)"]["ref_gru_energy_pJ"]
    bestsnn = dres["rate λ=8 target8%"]
    L = ["# 固化结果汇总 (Task A, subject-independent)\n",
         "所有数字来自 `results_taskA_*.json`; 图见 `figures/`。\n",
         "## 表1 · M1 基线 (full T=250)\n",
         "| 模型 | acc | macro-F1 |", "|---|---|---|"]
    for r in sorted(base["results"], key=lambda x: -x["test_macroF1"]):
        L.append(f"| {r['model'].upper()} | {r['test_acc']:.3f} | {r['test_macroF1']:.3f} |")
    L += ["\n## 表2 · M2 编码 × 发放率正则 (T=125)\n",
          "| 配置 | macro-F1 | vs GRU | 发放率 | 能耗(nJ) | vs GRU能耗 |",
          "|---|---|---|---|---|---|"]
    gf1 = next(r for r in deepen["results"] if r["model"].startswith("GRU"))["test_macroF1"]
    rows = [("direct", sres["SpikingGRU/direct"]), ("rate λ=0", sres["SpikingGRU/rate"]),
            ("rate λ=8 ★", bestsnn), ("delta k=1", sres["SpikingGRU/delta"]),
            ("delta k=0.5", dres["delta k=0.5"])]
    for lbl, r in rows:
        L.append(f"| {lbl} | {r['test_macroF1']:.3f} | {(r['test_macroF1']-gf1)*100:+.1f}pt | "
                 f"{r['firing_rate']*100:.1f}% | {r['energy_pJ']/1e3:.0f} | {gru_e/r['energy_pJ']:.0f}× |")
    L += ["\n## 表3 · 时间步消融 (rate λ=8)\n",
          "| T | SNN F1 | GRU F1 | 发放率 | 能耗(nJ) | vs T=250 |",
          "|---|---|---|---|---|---|"]
    drs = sorted(dec["results"], key=lambda x: -x["T"]); e0 = drs[0]["snn_energy_pJ"]
    for r in drs:
        L.append(f"| {r['T']} | {r['snn_macroF1']:.3f} | {r['gru_macroF1']:.3f} | "
                 f"{r['firing_rate']*100:.1f}% | {r['snn_energy_pJ']/1e3:.1f} | {e0/r['snn_energy_pJ']:.2f}× |")
    L += ["\n## 表4 · H2 切换提前预测 (去抖 k 扫描, 370 次切换)\n",
          "| 方法 | k | 提前量中位(ms) | 误触发/min | 检出率 |",
          "|---|---|---|---|---|"]
    for m in ["GRU/current", "SNN/current", "GRU/anticip"]:
        for k in sorted(h2["results"][m], key=int):
            d = h2["results"][m][k]
            L.append(f"| {m} | {k} | {d['lead_ms_median']:+.0f} | "
                     f"{d['false_switch_per_min']:.0f} | {d['detect_rate']*100:.0f}% |")
    L += ["\n## 头条数字\n",
          f"- **H1**: 最优 SNN (rate λ=8) macro-F1 **{bestsnn['test_macroF1']:.3f}** ≥ GRU 基线 {gf1:.3f} (+{(bestsnn['test_macroF1']-gf1)*100:.1f}pt)。",
          f"- **H3**: 发放率 **{bestsnn['firing_rate']*100:.1f}%**, 能耗 **{gru_e/bestsnn['energy_pJ']:.0f}×↓** vs 稠密 GRU; 真稀疏(操作数)占 {sres['GRU-ref(dense)']['ref_gru_macs']/bestsnn['synops']:.0f}×。",
          f"- **时间步**: T 砍到 32 (8×) 精度持平, 能耗再降 {e0/[r for r in dec['results'] if r['T']==32][0]['snn_energy_pJ']:.1f}×; T=16 SNN 专属断点。",
          "- **H2**: 提前量↔误触发硬权衡, SNN 不输 GRU (SNN/current k=3 中位 +62ms ≥ GRU/current +27ms); 部分达成。"]
    p = os.path.join(ROOT, "RESULTS_TABLES.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("wrote", p)


def main():
    base, snn, deepen, dec, h2 = (load("baselines"), load("snn"),
                                  load("deepen"), load("decimate"), load("h2"))
    fig_pareto(snn, deepen)
    fig_rate_reg(deepen)
    fig_encoding(snn, deepen)
    fig_timestep(dec)
    fig_h2(h2)
    fig_confusion(deepen)
    write_tables(base, snn, deepen, dec, h2)


if __name__ == "__main__":
    main()
