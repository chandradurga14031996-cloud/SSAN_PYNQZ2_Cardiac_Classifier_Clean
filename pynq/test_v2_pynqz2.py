#!/usr/bin/env python3
"""
PYNQ-Z2 Hardware Benchmark Runner for Compact SSAN V2.3 (0 DSPs, T_max=8, DTC@3)
Evaluates physical AXI DMA inference on mitbih_intra_test.npz and/or mitbih_inter_test.npz.
"""

import os
import sys
import time
import argparse
import numpy as np

CLASS_NAMES = ["Normal (N)", "SVEB (S)", "VEB (V)", "Fusion (F)"]


def run_board_eval(npz_path, bit_path, tmax=8):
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
    timesteps_used = np.zeros(num_beats, dtype=np.int64)
    latencies_ms = np.zeros(num_beats, dtype=np.float64)
    sparsity_list = np.zeros(num_beats, dtype=np.int64)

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
        exit_t = (raw_val >> 4) & 0x0F
        timesteps_used[i] = exit_t if exit_t > 0 else tmax
        sparsity_list[i] = (raw_val >> 8) & 0xFF
        latencies_ms[i] = (t1 - t0) * 1000.0

        if (i + 1) % 2000 == 0 or (i + 1) == num_beats:
            print(f"    [{i+1:5d}/{num_beats}] Avg Latency: {np.mean(latencies_ms[:i+1]):.3f} ms/beat | AvgT: {np.mean(timesteps_used[:i+1]):.2f}/{tmax}")

    total_sec = time.perf_counter() - t_start_total
    in_buf.freebuffer()
    out_buf.freebuffer()

    cm = np.zeros((4, 4), dtype=int)
    for tl, pl in zip(test_labels, preds):
        cm[tl, pl] += 1

    acc = (np.trace(cm) / np.sum(cm)) * 100.0
    avg_lat = float(np.mean(latencies_ms))
    max_lat = float(np.max(latencies_ms))
    throughput = num_beats / total_sec
    avg_t = float(np.mean(timesteps_used))
    savings = (1.0 - (avg_t / float(tmax))) * 100.0

    print("\n" + "=" * 78)
    print("  CLASSIFICATION REPORT & HARDWARE METRICS (FPGA HARDWARE @ 100 MHz)")
    print("=" * 78)
    print(f"  - Total Beats Evaluated    : {num_beats}")
    print(f"  - Overall Accuracy         : {acc:.2f}%")
    print(f"  - Measured Avg Latency     : {avg_lat:.3f} ms / beat (Max: {max_lat:.3f} ms)")
    print(f"  - Measured Throughput      : {throughput:.1f} beats / second")
    print(f"  - Average Timesteps (DTC)  : {avg_t:.2f} / {tmax}")
    print(f"  - Timestep / Energy Saving : {savings:.1f}%")
    print(f"  - Mean Spike Sparsity      : {np.mean(sparsity_list):.2f}%")
    print(f"  - Total Test Duration      : {total_sec:.3f} seconds")

    print("\nPer-Class Breakdown:")
    f1s = []
    for c in range(4):
        tp = cm[c, c]
        fp = np.sum(cm[:, c]) - tp
        fn = np.sum(cm[c, :]) - tp
        pr = (tp / (tp + fp + 1e-9)) * 100.0
        re = (tp / (tp + fn + 1e-9)) * 100.0
        f1 = (2 * pr * re) / (pr + re + 1e-9)
        f1s.append(f1)
        print(f"  {CLASS_NAMES[c]:14s} | Precision: {pr:6.2f}% | Recall: {re:6.2f}% | F1: {f1:6.2f}%")
    print(f"\n  Macro-Averaged F1-Score    : {np.mean(f1s):.2f}%")
    print("\n4x4 Confusion Matrix:")
    print(cm)
    print("=" * 78)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", default="mitbih_intra_test.npz")
    parser.add_argument("--bit", default="ssan_pynqz2_top.bit")
    parser.add_argument("--tmax", type=int, default=8)
    parser.add_argument("--both", action="store_true", help="Run both Intra and Inter board evaluations sequentially")
    args = parser.parse_args()
    if args.both:
        run_board_eval("mitbih_intra_test.npz", "ssan_pynqz2_top.bit", args.tmax)
        inter_bit = "ssan_pynqz2_v2_inter.bit" if os.path.exists("ssan_pynqz2_v2_inter.bit") else args.bit
        run_board_eval("mitbih_inter_test.npz", inter_bit, args.tmax)
    else:
        run_board_eval(args.npz, args.bit, args.tmax)
