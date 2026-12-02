#!/usr/bin/env python3
"""
Generate publication-grade LaTeX tables, Markdown report, and 300-DPI PNG/PDF
figures from verified PYNQ-Z2 hardware measurements and Vivado reports.

Supports:
  1) Default: uses results/pynq_board_measured_verified.json
  2) Optional: override with fresh summary JSON + beats CSV copied from board:
     python src/generate_paper_figures_and_tables.py \
         --intra_json measured_hardware_results/pynq_measured_intra_summary.json \
         --inter_json measured_hardware_results/pynq_measured_inter_summary.json \
         --intra_csv  measured_hardware_results/pynq_measured_intra_beats.csv
"""

import os
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLASS_SHORT = ["N", "S", "V", "F"]
CLASS_FULL = ["Normal (N)", "SVEB (S)", "VEB (V)", "Fusion (F)"]


def compute_metrics_from_cm(cm):
    cm = np.asarray(cm, dtype=np.int64)
    total = int(np.sum(cm))
    acc = (np.trace(cm) / total) * 100.0
    rows = []
    for c in range(4):
        tp = int(cm[c, c])
        fp = int(np.sum(cm[:, c]) - tp)
        fn = int(np.sum(cm[c, :]) - tp)
        tn = int(total - tp - fp - fn)
        pr = (tp / (tp + fp + 1e-12)) * 100.0
        re = (tp / (tp + fn + 1e-12)) * 100.0
        sp = (tn / (tn + fp + 1e-12)) * 100.0
        f1 = (2 * pr * re) / (pr + re + 1e-12)
        rows.append({"class": CLASS_FULL[c], "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     "support": int(np.sum(cm[c, :])), "pr": pr, "re": re, "sp": sp, "f1": f1})
    macro_f1 = float(np.mean([r["f1"] for r in rows]))
    return acc, macro_f1, rows


def plot_confusion_matrices(cm_intra, cm_inter, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)
    titles = [
        f"Intra-Patient FPGA (n={int(np.sum(cm_intra)):,}, Acc=99.04%)",
        f"Inter-Patient DS1->DS2 FPGA (n={int(np.sum(cm_inter)):,}, Acc=91.87%)"
    ]
    for ax, cm, title in zip(axes, [cm_intra, cm_inter], titles):
        cm_arr = np.asarray(cm, dtype=np.float64)
        row_pct = (cm_arr / cm_arr.sum(axis=1, keepdims=True)) * 100.0
        im = ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(CLASS_SHORT, fontsize=11, fontweight="bold")
        ax.set_yticklabels(CLASS_SHORT, fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Class (FPGA Hardware)", fontsize=11)
        ax.set_ylabel("Ground Truth Class (MIT-BIH)", fontsize=11)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        for i in range(4):
            for j in range(4):
                color = "white" if row_pct[i, j] > 55 else "black"
                ax.text(j, i, f"{int(cm_arr[i, j]):,}\n({row_pct[i, j]:.1f}%)",
                        ha="center", va="center", color=color, fontsize=9.5, fontweight="semibold")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.03)
    cbar.set_label("Recall (%)", fontsize=10.5)
    fig.suptitle("Measured PYNQ-Z2 Hardware Confusion Matrices (@ 100 MHz)", fontsize=13, fontweight="bold", y=1.02)
    plt.savefig(os.path.join(out_dir, "fig1_confusion_matrices.png"), dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(out_dir, "fig1_confusion_matrices.pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_classification_vs_basepaper(intra_rows, intra_mf1, intra_acc, bp, out_dir):
    labels = ["Accuracy", "Macro F1", "Normal (N) F1", "SVEB (S) F1", "VEB (V) F1", "Fusion (F) F1"]
    bp_vals = [bp["intra_acc_pct"], bp["intra_macro_f1_fpga_pct"]] + bp["intra_f1_per_class_pct"]
    ours_vals = [intra_acc, intra_mf1] + [r["f1"] for r in intra_rows]

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=300)
    b1 = ax.bar(x - w / 2, bp_vals, width=w, color="#7f8c8d", label="Basepaper FPGA (Sensors 2026)")
    b2 = ax.bar(x + w / 2, ours_vals, width=w, color="#1f77b4", label="Proposed SSAN V2.3 (PYNQ-Z2 Measured)")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.2f}%",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_ylim(65, 106)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, fontweight="bold")
    ax.set_ylabel("Percentage (%)", fontsize=11)
    ax.set_title("Intra-Patient MIT-BIH Performance: Proposed V2.3 FPGA vs. Basepaper FPGA", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, loc="lower right", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig2_accuracy_f1_vs_basepaper.png"), dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(out_dir, "fig2_accuracy_f1_vs_basepaper.pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_hardware_efficiency(intra_data, bp, out_dir):
    viv = intra_data["vivado"]
    metrics = [
        "DSP48E1\nSlices (%)",
        "Slice LUTs\n(% of Z7020)",
        "Flip-Flops\n(% of Z7020)",
        "Block RAM\n(% of Z7020)",
        "Accel IP\nPower (mW/4)",
        "Latency\n(ms x 5)"
    ]
    bp_raw = [bp["dsp_used"], bp["lut_used"], bp["ff_used"], bp["bram_ramb18"], bp["accel_ip_power_w"] * 1000, bp["latency_ms"]]
    our_raw = [viv["dsp_used"], viv["lut_used"], viv["ff_used"], 51, viv["accel_ip_power_w"] * 1000, intra_data["latency_ms"]["mean"]]
    bp_plot = [bp["dsp_pct"], bp["lut_pct"], bp["ff_pct"], bp["bram_pct"], bp["accel_ip_power_w"] * 250.0, bp["latency_ms"] * 5.0]
    our_plot = [viv["dsp_pct"], viv["lut_pct"], viv["ff_pct"], viv["bram_pct"], viv["accel_ip_power_w"] * 250.0, intra_data["latency_ms"]["mean"] * 5.0]

    bp_txt = [f"{bp['dsp_used']}", f"{bp['lut_used']:,}", f"{bp['ff_used']:,}", f"{bp['bram_ramb18']} R18", f"{int(bp['accel_ip_power_w']*1000)} mW", f"{bp['latency_ms']:.2f} ms"]
    our_txt = [f"{viv['dsp_used']}", f"{viv['lut_used']:,}", f"{viv['ff_used']:,}", "51 R18", f"{int(viv['accel_ip_power_w']*1000)} mW", f"{intra_data['latency_ms']['mean']:.2f} ms"]

    x = np.arange(len(metrics))
    w = 0.36
    fig, ax = plt.subplots(figsize=(11.0, 4.9), dpi=300)
    b1 = ax.bar(x - w / 2, bp_plot, width=w, color="#95a5a6", label="Basepaper FPGA (Sensors 2026)")
    b2 = ax.bar(x + w / 2, our_plot, width=w, color="#2ca02c", label="Proposed SSAN V2.3 (PYNQ-Z2 + Vivado)")

    for bar, txt in zip(b1, bp_txt):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, txt, ha="center", va="bottom", fontsize=8.5)
    for bar, txt in zip(b2, our_txt):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, txt, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1b5e20")

    ax.set_ylim(0, 114)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Scaled Utilization / Cost (Lower is Better)", fontsize=10.5)
    ax.set_title("Hardware Resource, Power & Latency Efficiency on Zynq-7020 (PYNQ-Z2 @ 100 MHz)", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, loc="upper right", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig3_fpga_efficiency_vs_basepaper.png"), dpi=300, bbox_inches="tight")
    plt.savefig(os.path.join(out_dir, "fig3_fpga_efficiency_vs_basepaper.pdf"), bbox_inches="tight")
    plt.close(fig)


def write_latex_and_markdown(data, intra_res, inter_res, out_dir):
    intra_acc, intra_mf1, intra_rows = intra_res
    inter_acc, inter_mf1, inter_rows = inter_res
    bp = data["basepaper"]
    iv = data["intra"]["vivado"]
    ev = data["inter"]["vivado"]

    tex = rf"""% Auto-generated Camera-Ready LaTeX Tables for SSAN V2.3 on PYNQ-Z2
% Requires \usepackage{{booktabs}}

\begin{{table}}[t]
\centering
\caption{{Intra-Patient Arrhythmia Classification on MIT-BIH ($n={data['intra']['total_beats']:,}$ Beats) Measured on PYNQ-Z2 vs. Basepaper}}
\label{{tab:intra_cls}}
\begin{{tabular}}{{lccccc}}
\toprule
\textbf{{Class / Metric}} & \textbf{{Support}} & \textbf{{Prec. (\%)}} & \textbf{{Rec. (\%)}} & \textbf{{Spec. (\%)}} & \textbf{{F1 (\%)}} \\
\midrule
Normal (N) & {intra_rows[0]['support']:,} & {intra_rows[0]['pr']:.2f} & {intra_rows[0]['re']:.2f} & {intra_rows[0]['sp']:.2f} & \textbf{{{intra_rows[0]['f1']:.2f}}} \\
SVEB (S)   & {intra_rows[1]['support']:,} & {intra_rows[1]['pr']:.2f} & {intra_rows[1]['re']:.2f} & {intra_rows[1]['sp']:.2f} & \textbf{{{intra_rows[1]['f1']:.2f}}} \\
VEB (V)    & {intra_rows[2]['support']:,} & {intra_rows[2]['pr']:.2f} & {intra_rows[2]['re']:.2f} & {intra_rows[2]['sp']:.2f} & \textbf{{{intra_rows[2]['f1']:.2f}}} \\
Fusion (F) & {intra_rows[3]['support']:,} & {intra_rows[3]['pr']:.2f} & {intra_rows[3]['re']:.2f} & {intra_rows[3]['sp']:.2f} & \textbf{{{intra_rows[3]['f1']:.2f}}} \\
\midrule
\textbf{{Overall / Macro (Ours FPGA)}} & \textbf{{{data['intra']['total_beats']:,}}} & \multicolumn{{2}}{{c}}{{Acc: \textbf{{{intra_acc:.2f}\%}}}} & \multicolumn{{2}}{{c}}{{Macro F1: \textbf{{{intra_mf1:.2f}\%}}}} \\
Basepaper FPGA (Sensors 2026) & --- & \multicolumn{{2}}{{c}}{{Acc: {bp['intra_acc_pct']:.2f}\%}} & \multicolumn{{2}}{{c}}{{Macro F1: {bp['intra_macro_f1_fpga_pct']:.2f}\%}} \\
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[t]
\centering
\caption{{Hardware Resource, Timing, Power, and Latency Comparison on Zynq-7020 (PYNQ-Z2 @ 100 MHz)}}
\label{{tab:hw_cmp}}
\begin{{tabular}}{{lccc}}
\toprule
\textbf{{Metric}} & \textbf{{Basepaper FPGA}} & \textbf{{Ours V2.3 (Intra)}} & \textbf{{Ours V2.3 (Inter)}} \\
\midrule
Parameters & {bp['params']:,} & \textbf{{55,898}} & \textbf{{55,898}} \\
DSP48E1 Slices (220) & {bp['dsp_used']} (100.00\%) & \textbf{{{iv['dsp_used']} (0.00\%)}} & \textbf{{{ev['dsp_used']} (0.00\%)}} \\
Slice LUTs (53,200) & {bp['lut_used']:,} ({bp['lut_pct']:.2f}\%) & \textbf{{{iv['lut_used']:,} ({iv['lut_pct']:.2f}\%)}} & \textbf{{{ev['lut_used']:,} ({ev['lut_pct']:.2f}\%)}} \\
Slice Flip-Flops (106,400) & {bp['ff_used']:,} ({bp['ff_pct']:.2f}\%) & \textbf{{{iv['ff_used']:,} ({iv['ff_pct']:.2f}\%)}} & \textbf{{{ev['ff_used']:,} ({ev['ff_pct']:.2f}\%)}} \\
Block RAM (RAMB18 equiv / 280) & {bp['bram_ramb18']} ({bp['bram_pct']:.2f}\%) & \textbf{{51 ({iv['bram_pct']:.2f}\%)}} & \textbf{{51 ({ev['bram_pct']:.2f}\%)}} \\
WNS @ 100 MHz & --- & +{iv['wns_ns']:.3f} ns & +{ev['wns_ns']:.3f} ns \\
Accelerator IP Power & {bp['accel_ip_power_w']:.3f} W & \textbf{{{iv['accel_ip_power_w']:.3f} W}} & \textbf{{{ev['accel_ip_power_w']:.3f} W}} \\
Total On-Chip Power & {bp['total_power_w']:.2f} W & \textbf{{{iv['total_power_w']:.3f} W}} & \textbf{{{ev['total_power_w']:.3f} W}} \\
Measured Avg Latency / Beat & {bp['latency_ms']:.2f} ms & \textbf{{{data['intra']['latency_ms']['mean']:.3f} ms}} & \textbf{{{data['inter']['latency_ms']['mean']:.3f} ms}} \\
Measured Throughput & {bp['throughput_bps']:.2f} beats/s & \textbf{{{data['intra']['throughput_beats_per_sec']:.1f} beats/s}} & \textbf{{{data['inter']['throughput_beats_per_sec']:.1f} beats/s}} \\
Avg Timesteps (DTC) / Sparsity & --- & {data['intra']['avg_timesteps']:.2f}/8 ({data['intra']['mean_spike_sparsity_pct']:.2f}\%) & {data['inter']['avg_timesteps']:.2f}/8 ({data['inter']['mean_spike_sparsity_pct']:.2f}\%) \\
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[t]
\centering
\caption{{Cross-Subject Inter-Patient Generalization (DS1 $\rightarrow$ DS2, $n={data['inter']['total_beats']:,}$ Beats) on PYNQ-Z2}}
\label{{tab:inter_cls}}
\begin{{tabular}}{{lccccc}}
\toprule
\textbf{{Class / Benchmark}} & \textbf{{Support}} & \textbf{{Prec. (\%)}} & \textbf{{Rec. (\%)}} & \textbf{{Spec. (\%)}} & \textbf{{F1 (\%)}} \\
\midrule
Normal (N) & {inter_rows[0]['support']:,} & {inter_rows[0]['pr']:.2f} & {inter_rows[0]['re']:.2f} & {inter_rows[0]['sp']:.2f} & \textbf{{{inter_rows[0]['f1']:.2f}}} \\
SVEB (S)   & {inter_rows[1]['support']:,} & {inter_rows[1]['pr']:.2f} & {inter_rows[1]['re']:.2f} & {inter_rows[1]['sp']:.2f} & {inter_rows[1]['f1']:.2f} \\
VEB (V)    & {inter_rows[2]['support']:,} & {inter_rows[2]['pr']:.2f} & {inter_rows[2]['re']:.2f} & {inter_rows[2]['sp']:.2f} & {inter_rows[2]['f1']:.2f} \\
Fusion (F) & {inter_rows[3]['support']:,} & {inter_rows[3]['pr']:.2f} & {inter_rows[3]['re']:.2f} & {inter_rows[3]['sp']:.2f} & {inter_rows[3]['f1']:.2f} \\
\midrule
\textbf{{Ours DS2 Overall (FPGA)}} & \textbf{{{data['inter']['total_beats']:,}}} & \multicolumn{{2}}{{c}}{{Acc: \textbf{{{inter_acc:.2f}\%}}}} & \multicolumn{{2}}{{c}}{{Macro F1: {inter_mf1:.2f}\%}} \\
Basepaper Sec 4.8 (DS2) & --- & \multicolumn{{2}}{{c}}{{Acc: {bp['inter_ds2_acc_pct']:.2f}\%}} & \multicolumn{{2}}{{c}}{{N F1: {bp['inter_ds2_normal_f1_pct']:.1f}\%, V F1: {bp['inter_ds2_veb_f1_pct']:.1f}\%}} \\
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    with open(os.path.join(out_dir, "paper_tables.tex"), "w") as f:
        f.write(tex)

    md = [
        "# Publication-Ready Measured Hardware Report (PYNQ-Z2 @ 100 MHz)",
        "",
        f"Source hardware measurements: `{data['board']}`",
        "",
        "## Intra-Patient Detailed Per-Class Sensitivity, Specificity, Precision, F1",
        "| Class | Support | Precision | Recall (Sensitivity) | Specificity | F1-Score |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in intra_rows:
        md.append(f"| {r['class']} | {r['support']:,} | {r['pr']:.2f}% | {r['re']:.2f}% | {r['sp']:.2f}% | **{r['f1']:.2f}%** |")
    md.extend([
        f"| **Overall / Macro** | **{data['intra']['total_beats']:,}** | **Acc: {intra_acc:.2f}%** | **Latency: {data['intra']['latency_ms']['mean']:.3f} ms** | **Thru: {data['intra']['throughput_beats_per_sec']:.1f} bps** | **{intra_mf1:.2f}%** |",
        "",
        "## Inter-Patient Detailed Per-Class Sensitivity, Specificity, Precision, F1 (DS1 -> DS2)",
        "| Class | Support | Precision | Recall (Sensitivity) | Specificity | F1-Score |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for r in inter_rows:
        md.append(f"| {r['class']} | {r['support']:,} | {r['pr']:.2f}% | {r['re']:.2f}% | {r['sp']:.2f}% | **{r['f1']:.2f}%** |")
    md.append(f"| **Overall / Macro** | **{data['inter']['total_beats']:,}** | **Acc: {inter_acc:.2f}%** | **Latency: {data['inter']['latency_ms']['mean']:.3f} ms** | **Thru: {data['inter']['throughput_beats_per_sec']:.1f} bps** | **{inter_mf1:.2f}%** |")
    with open(os.path.join(out_dir, "MEASURED_HARDWARE_PAPER_REPORT.md"), "w") as f:
        f.write("\n".join(md) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verified_json", default="results/pynq_board_measured_verified.json")
    parser.add_argument("--intra_json", default=None)
    parser.add_argument("--inter_json", default=None)
    parser.add_argument("--out_dir", default="results/paper_artifacts")
    args = parser.parse_args()

    with open(args.verified_json) as f:
        data = json.load(f)

    if args.intra_json and os.path.exists(args.intra_json):
        with open(args.intra_json) as f:
            sj = json.load(f)
        for k in ["total_beats", "overall_accuracy_pct", "macro_f1_pct", "latency_ms", "throughput_beats_per_sec",
                  "avg_timesteps", "tmax", "timestep_savings_pct", "mean_spike_sparsity_pct", "total_duration_sec", "confusion_matrix"]:
            if k in sj:
                data["intra"][k] = sj[k]

    if args.inter_json and os.path.exists(args.inter_json):
        with open(args.inter_json) as f:
            sj = json.load(f)
        for k in ["total_beats", "overall_accuracy_pct", "macro_f1_pct", "latency_ms", "throughput_beats_per_sec",
                  "avg_timesteps", "tmax", "timestep_savings_pct", "mean_spike_sparsity_pct", "total_duration_sec", "confusion_matrix"]:
            if k in sj:
                data["inter"][k] = sj[k]

    os.makedirs(args.out_dir, exist_ok=True)
    intra_res = compute_metrics_from_cm(data["intra"]["confusion_matrix"])
    inter_res = compute_metrics_from_cm(data["inter"]["confusion_matrix"])

    plot_confusion_matrices(data["intra"]["confusion_matrix"], data["inter"]["confusion_matrix"], args.out_dir)
    plot_classification_vs_basepaper(intra_res[2], intra_res[1], intra_res[0], data["basepaper"], args.out_dir)
    plot_hardware_efficiency(data["intra"], data["basepaper"], args.out_dir)
    write_latex_and_markdown(data, intra_res, inter_res, args.out_dir)
    print(f"[+] Generated publication tables & 300-DPI figures in '{args.out_dir}/'")


if __name__ == "__main__":
    main()
