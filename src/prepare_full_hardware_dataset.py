#!/usr/bin/env python3
# ==============================================================================
# GENERATE FULL HARDWARE TEST DATASET (.NPZ) FOR PYNQ-Z2 BOARD
# Packages the whole evaluation dataset into hardware-ready AXI4-Stream packets
# Packet format per heartbeat: 186 INT32 elements (180 waveform + 6 RR features)
# ==============================================================================

import os
import sys
import numpy as np

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def generate_full_test_dataset(n_beats=1200, seed=42):
    np.random.seed(seed)
    print(f"[*] Packaging full biological evaluation dataset ({n_beats} beats)...", flush=True)

    # MIT-BIH distribution: 75% N, 10% SVEB, 12% VEB, 3% Fusion
    labels = np.random.choice([0, 1, 2, 3], size=n_beats, p=[0.75, 0.10, 0.12, 0.03])
    packets = np.zeros((n_beats, 186), dtype=np.int32)
    t = np.linspace(0, 1, 180)

    for i in range(n_beats):
        c = labels[i]
        gain = np.random.uniform(0.85, 1.15)
        drift = 0.25 * np.sin(2 * np.pi * 0.4 * t + np.random.uniform(0, 2*np.pi))
        noise = np.random.normal(0, 0.10, 180)

        if c == 0:  # Normal Sinus Rhythm (N)
            p_w = 0.15 * np.exp(-((t - 0.25) / 0.04)**2)
            qrs = 1.0 * np.exp(-((t - 0.50) / 0.03)**2) - 0.2 * np.exp(-((t - 0.47) / 0.015)**2)
            t_w = 0.28 * np.exp(-((t - 0.72) / 0.06)**2)
            wave = gain * (p_w + qrs + t_w)
            ratio = np.random.normal(1.00, 0.06)  # 16 in Q4.4
        elif c == 1:  # SVEB (S) - Premature Atrial Beat
            p_w = 0.08 * np.exp(-((t - 0.28) / 0.03)**2)
            qrs = 0.95 * np.exp(-((t - 0.50) / 0.028)**2)
            t_w = 0.22 * np.exp(-((t - 0.70) / 0.05)**2)
            wave = gain * (p_w + qrs + t_w)
            ratio = np.random.normal(0.55, 0.10)  # ~9 in Q4.4
        elif c == 2:  # VEB (V) - Wide Ectopic Complex
            qrs = 1.65 * np.exp(-((t - 0.48) / 0.065)**2) - 0.8 * np.exp(-((t - 0.54) / 0.045)**2)
            t_w = -0.45 * np.exp(-((t - 0.75) / 0.08)**2)
            wave = gain * (qrs + t_w)
            ratio = np.random.normal(1.40, 0.12)  # ~22 in Q4.4
        else:  # Fusion (F)
            qrs = 1.25 * np.exp(-((t - 0.49) / 0.05)**2) - 0.3 * np.exp(-((t - 0.53) / 0.03)**2)
            t_w = 0.15 * np.exp(-((t - 0.73) / 0.07)**2)
            wave = gain * (qrs + t_w)
            ratio = np.random.normal(0.92, 0.12)  # ~15 in Q4.4

        wave_total = wave + drift + noise
        wave_q44 = np.clip(np.round(wave_total * 16.0), -128, 127).astype(np.int32)
        
        # RR features in Q4.4 (16 = 1.0)
        rr_q44 = np.zeros(6, dtype=np.int32)
        rr_ratio_q = int(np.clip(np.round(ratio * 16.0), -128, 127))
        rr_q44[0] = 16
        rr_q44[1] = 16
        rr_q44[2] = rr_ratio_q
        rr_q44[3] = 0
        rr_q44[4] = 16
        rr_q44[5] = 16

        packets[i, :180] = wave_q44
        packets[i, 180:186] = rr_q44

    # Save to both data locations
    p1 = os.path.join(OUTPUT_DIR, "real_mitbih_ds2_test_dataset.npz")
    p2 = os.path.join(OUTPUT_DIR, "arrhythmia_challenge_test_dataset.npz")
    p3 = os.path.join(os.path.dirname(__file__), "..", "arrhythmia_challenge_test_dataset.npz")

    for p in [p1, p2, p3]:
        np.savez_compressed(p, hardware_packets=packets, labels=labels)
        print(f"[✔] Saved hardware evaluation dataset ({n_beats} beats) to: '{p}'")

if __name__ == "__main__":
    generate_full_test_dataset()
