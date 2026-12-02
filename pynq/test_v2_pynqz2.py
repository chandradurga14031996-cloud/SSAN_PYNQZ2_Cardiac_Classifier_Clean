#!/usr/bin/env python3
"""
PYNQ-Z2 Hardware Benchmark Runner for Compact SSAN V2.3 (0 DSPs, T_max=8, DTC@3)
Evaluates physical AXI DMA inference on mitbih_intra_test.npz and/or mitbih_inter_test.npz.
"""

import os
import sys
import csv
import json
import time
import hashlib
import argparse
import numpy as np

CLASS_NAMES = ["Normal (N)", "SVEB (S)", "VEB (V)", "Fusion (F)"]


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_board_eval(npz_path, bit_path, tmax=8, save_dir="measured_hardware_results"):
    from pynq import Overlay, allocate

    print("=" * 78)
    print(f"  PYNQ-Z2 V2.3 HARDWARE BENCHMARK | Bitstream: {os.path.basename(bit_path)}")
    print("=" * 78)

    data = np.load(npz_path)
    test_packets = data["hardware_packets"].astype(np.int32)
    test_labels = data["labels"].astype(np.int64)
    if np.max(np.abs(test_packets)) > 128:
        test_packets = np.clip(test_packets >> 8, -128, 127).astype(np.int32)

    num_beats = len(test_labels)
    counts = [int(np.sum(test_labels == i)) for i in range(4)]
    print(f"[*] Dataset: {npz_path} ({num_beats} beats)")
    print(f"    Distribution: N={counts[0]} | S={counts[1]} | V={counts[2]} | F={counts[3]}")

    ol = Overlay(bit_path)
    dma = ol.axi_dma_0

    in_buf = allocate(shape=(186,), dtype=np.int32)
    out_buf = allocate(shape=(1,), dtype=np.uint32)

    # Warmup
    in_buf[:] = test_packets[0]
    dma.recvchannel.transfer(out_buf)
    dma.sendchannel.transfer(in_buf)
    dma.sendchannel.wait()
    dma.recvchannel.wait()

    preds = np.zeros(num_beats, dtype=np.int64)
    s1_preds = np.zeros(num_beats, dtype=np.int64)
    timesteps_used = np.zeros(num_beats, dtype=np.int64)
    latencies_ms = np.zeros(num_beats, dtype=np.float64)
    sparsity_list = np.zeros(num_beats, dtype=np.int64)
    sops_list = np.zeros(num_beats, dtype=np.int64)

    t_start_total = time.perf_counter()
    for i in range(num_beats):
        in_buf[:] = test_packets[i]
        t0 = time.perf_counter()
        dma.recvchannel.transfer(out_buf)
        dma.sendchannel.transfer(in_buf)
        dma.sendchannel.wait()
        dma.recvchannel.wait()
        t1 = time.perf_counter()

        raw_val = int(out_buf[0])
        preds[i] = raw_val & 0x03
        s1_preds[i] = (raw_val >> 2) & 0x03
        exit_t = (raw_val >> 4) & 0x0F
        timesteps_used[i] = exit_t if exit_t > 0 else tmax
        sparsity_list[i] = (raw_val >> 8) & 0xFF
        sops_list[i] = (raw_val >> 16) & 0xFFFF
        latencies_ms[i] = (t1 - t0) * 1000.0

        if (i + 1) % 2000 == 0 or (i + 1) == num_beats:
            print(f"    [{i+1:5d}/{num_beats}] Avg Latency: {np.mean(latencies_ms[:i+1]):.3f} ms/beat | AvgT: {np.mean(timesteps_used[:i+1]):.2f}/{tmax}", flush=True)

    total_sec = time.perf_counter() - t_start_total
    in_buf.freebuffer()
    out_buf.freebuffer()

    cm = np.zeros((4, 4), dtype=int)
    for tl, pl in zip(test_labels, preds):
        cm[tl, pl] += 1

    acc = float((np.trace(cm) / np.sum(cm)) * 100.0)
    avg_lat = float(np.mean(latencies_ms))
    med_lat = float(np.median(latencies_ms))
    p95_lat = float(np.percentile(latencies_ms, 95))
    p99_lat = float(np.percentile(latencies_ms, 99))
    min_lat = float(np.min(latencies_ms))
    max_lat = float(np.max(latencies_ms))
    throughput = float(num_beats / total_sec)
    avg_t = float(np.mean(timesteps_used))
    savings = float((1.0 - (avg_t / float(tmax))) * 100.0)
    mean_spar = float(np.mean(sparsity_list))

    per_class = []
    f1s = []
    for c in range(4):
        tp = int(cm[c, c])
        fp = int(np.sum(cm[:, c]) - tp)
        fn = int(np.sum(cm[c, :]) - tp)
        tn = int(np.sum(cm) - tp - fp - fn)
        pr = float((tp / (tp + fp + 1e-9)) * 100.0)
        re = float((tp / (tp + fn + 1e-9)) * 100.0)
        sp = float((tn / (tn + fp + 1e-9)) * 100.0)
        f1 = float((2 * pr * re) / (pr + re + 1e-9))
        f1s.append(f1)
        per_class.append({
            "class": CLASS_NAMES[c],
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision_pct": round(pr, 4),
            "recall_sensitivity_pct": round(re, 4),
            "specificity_pct": round(sp, 4),
            "f1_pct": round(f1, 4),
        })
    macro_f1 = float(np.mean(f1s))

    lines = [
        "=" * 78,
        "  CLASSIFICATION REPORT & HARDWARE METRICS (FPGA HARDWARE @ 100 MHz)",
        "=" * 78,
        f"  - Bitstream                : {os.path.basename(bit_path)}",
        f"  - Dataset                  : {os.path.basename(npz_path)}",
        f"  - Total Beats Evaluated    : {num_beats}",
        f"  - Overall Accuracy         : {acc:.2f}%",
        f"  - Macro-Averaged F1-Score  : {macro_f1:.2f}%",
        f"  - Measured Avg Latency     : {avg_lat:.3f} ms / beat (Min: {min_lat:.3f}, P50: {med_lat:.3f}, P95: {p95_lat:.3f}, P99: {p99_lat:.3f}, Max: {max_lat:.3f} ms)",
        f"  - Measured Throughput      : {throughput:.1f} beats / second",
        f"  - Average Timesteps (DTC)  : {avg_t:.2f} / {tmax}",
        f"  - Timestep / Energy Saving : {savings:.1f}%",
        f"  - Mean Spike Sparsity      : {mean_spar:.2f}%",
        f"  - Total Test Duration      : {total_sec:.3f} seconds",
        "",
        "Per-Class Breakdown:",
    ]
    for pc in per_class:
        lines.append(
            f"  {pc['class']:14s} | Precision: {pc['precision_pct']:6.2f}% | Recall: {pc['recall_sensitivity_pct']:6.2f}% | Spec: {pc['specificity_pct']:6.2f}% | F1: {pc['f1_pct']:6.2f}%"
        )
    lines.extend(["", "4x4 Confusion Matrix:", str(cm), "=" * 78])
    report_txt = "\n".join(lines)
    print("\n" + report_txt)

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        npz_base = os.path.basename(npz_path).lower()
        tag = "intra" if "intra" in npz_base else ("inter" if "inter" in npz_base else os.path.splitext(npz_base)[0])

        summary = {
            "protocol": tag,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "board": "AMD-Xilinx PYNQ-Z2 (xc7z020clg400-1 @ 100 MHz)",
            "bitstream": os.path.basename(bit_path),
            "bitstream_sha256": file_sha256(bit_path) if os.path.exists(bit_path) else None,
            "dataset": os.path.basename(npz_path),
            "total_beats": int(num_beats),
            "overall_accuracy_pct": round(acc, 4),
            "macro_f1_pct": round(macro_f1, 4),
            "latency_ms": {
                "mean": round(avg_lat, 4),
                "min": round(min_lat, 4),
                "median": round(med_lat, 4),
                "p95": round(p95_lat, 4),
                "p99": round(p99_lat, 4),
                "max": round(max_lat, 4),
            },
            "throughput_beats_per_sec": round(throughput, 2),
            "avg_timesteps": round(avg_t, 4),
            "tmax": int(tmax),
            "timestep_savings_pct": round(savings, 2),
            "mean_spike_sparsity_pct": round(mean_spar, 2),
            "total_duration_sec": round(total_sec, 3),
            "per_class": per_class,
            "confusion_matrix": cm.tolist(),
        }
        sum_path = os.path.join(save_dir, f"pynq_measured_{tag}_summary.json")
        csv_path = os.path.join(save_dir, f"pynq_measured_{tag}_beats.csv")
        txt_path = os.path.join(save_dir, f"pynq_measured_{tag}_report.txt")

        with open(sum_path, "w") as fj:
            json.dump(summary, fj, indent=2)
        with open(txt_path, "w") as ft:
            ft.write(report_txt + "\n")
        with open(csv_path, "w", newline="") as fc:
            w = csv.writer(fc)
            w.writerow(["beat_idx", "true_class", "pred_class", "stage1_pred", "timesteps", "latency_ms", "sparsity_pct", "sops_sat16"])
            for idx_b in range(num_beats):
                w.writerow([
                    idx_b, int(test_labels[idx_b]), int(preds[idx_b]), int(s1_preds[idx_b]),
                    int(timesteps_used[idx_b]), round(float(latencies_ms[idx_b]), 4),
                    int(sparsity_list[idx_b]), int(sops_list[idx_b])
                ])
        print(f"[+] Saved publication artifacts to '{save_dir}/': {os.path.basename(sum_path)}, {os.path.basename(csv_path)}, {os.path.basename(txt_path)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", default="mitbih_intra_test.npz")
    parser.add_argument("--bit", default="ssan_pynqz2_top.bit")
    parser.add_argument("--tmax", type=int, default=8)
    parser.add_argument("--save_dir", default="measured_hardware_results")
    parser.add_argument("--both", action="store_true", help="Run both Intra and Inter board evaluations sequentially")
    args = parser.parse_args()
    if args.both:
        run_board_eval("mitbih_intra_test.npz", "ssan_pynqz2_top.bit", args.tmax, args.save_dir)
        inter_bit = "ssan_pynqz2_v2_inter.bit" if os.path.exists("ssan_pynqz2_v2_inter.bit") else args.bit
        run_board_eval("mitbih_inter_test.npz", inter_bit, args.tmax, args.save_dir)
    else:
        run_board_eval(args.npz, args.bit, args.tmax, args.save_dir)
