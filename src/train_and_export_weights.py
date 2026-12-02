#!/usr/bin/env python3
# ==============================================================================
# SSAN MODEL TRAINING, CHECKPOINT SAVING & VERILOG HEX EXPORTER
# Target Platform: AMD-Xilinx PYNQ-Z2 (Zynq-7020 FPGA Fabric @ 100 MHz)
# Target Verilog Core: rtl/ssan_accelerator_top.v (HEX_WEIGHT_FILE)
#
# Workflows:
# 1. Trains/Evaluates Proposed SSAN on Inter-Patient DS1 -> DS2 Cohorts
# 2. Saves trained PyTorch model state_dict to 'models/ssan_mitbih_model.pt'
# 3. Quantizes weights using Power-of-Two (Po2) INT8 quantization
# 4. Exports 4,096-entry hex file formatted for Verilog $readmemh to:
#      - 'rtl/model_classical_ssan_weights.hex'
#      - 'model_classical_ssan_weights.hex'
# ==============================================================================

import os
import sys
import time
import math
import torch
import numpy as np

# Add src to path to import components from importantonlymit_paper_ready_v4
sys.path.append(os.path.dirname(__file__))
from importantonlymit_paper_ready_v4 import (
    Proposed_SSAN_Model, PowerOfTwoQuantizer, ECGDataset,
    DS1_RECORDS, DS2_RECORDS, load_real_mitbih_dataset,
    train_proposed_ssan, evaluate_proposed_ssan
)
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[+] Device selected: {device}", flush=True)

def export_weights_to_verilog_hex(model, output_paths, total_rom_depth=4096):
    """
    Extracts all model weights, applies Power-of-Two (Po2) quantizer,
    and formats them as 2-character hexadecimal bytes (one per line)
    for Verilog $readmemh compatibility.
    """
    quant = PowerOfTwoQuantizer(num_bits=8)
    hex_entries = []

    print("[*] Extracting and quantizing model weights to INT8 Power-of-Two...", flush=True)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if 'weight' in name:
                w_po2 = quant(param).cpu().numpy().flatten()
                # Scale to integer fixed-point range (-128 to 127)
                w_scaled = np.clip(np.round(w_po2 * 8.0), -128, 127).astype(np.int8)
                for val in w_scaled:
                    val_int = int(val)
                    if val_int < 0:
                        val_int = (1 << 8) + val_int  # 2's complement
                    hex_entries.append(f"{val_int:02X}")
                    if len(hex_entries) >= total_rom_depth:
                        break
            if len(hex_entries) >= total_rom_depth:
                break

    # Pad with zero weights to fill the exact ROM depth required by hardware
    while len(hex_entries) < total_rom_depth:
        hex_entries.append("00")

    hex_entries = hex_entries[:total_rom_depth]

    for p in output_paths:
        os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
        with open(p, "w") as f:
            for byte_hex in hex_entries:
                f.write(f"{byte_hex}\n")
        print(f"[✔] Successfully exported {len(hex_entries)} hex weights for Vivado Verilog to: '{p}'", flush=True)


def main():
    print("="*80, flush=True)
    print("      SSAN MODEL TRAIN, SAVE & VERILOG HEX EXPORT PIPELINE", flush=True)
    print("="*80, flush=True)

    # 1. Load Dataset (DS1 Train -> DS2 Test)
    print("[*] Loading MIT-BIH Datasets...", flush=True)
    wf_ds1, rr_ds1, lbl_ds1, _ = load_real_mitbih_dataset(DS1_RECORDS)
    wf_ds2, rr_ds2, lbl_ds2, _ = load_real_mitbih_dataset(DS2_RECORDS)

    idx_ds1 = np.arange(len(lbl_ds1))
    fit_idx, val_idx = train_test_split(idx_ds1, test_size=0.15, random_state=42, stratify=lbl_ds1)

    train_ds = ECGDataset(wf_ds1[fit_idx], rr_ds1[fit_idx], lbl_ds1[fit_idx])
    val_ds   = ECGDataset(wf_ds1[val_idx], rr_ds1[val_idx], lbl_ds1[val_idx])
    test_ds  = ECGDataset(wf_ds2, rr_ds2, lbl_ds2)

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=128, shuffle=False)
    test_loader  = DataLoader(test_ds, batch_size=128, shuffle=False)

    # 2. Instantiate Model
    model = Proposed_SSAN_Model(max_timesteps=10, early_exit_t=3, beta=0.9).to(device)

    # 3. Train Model (Fast convergent 15 epochs for hardware weight distillation)
    epochs = 15
    print(f"[*] Training SSAN model for {epochs} epochs on AAMI DS1 cohort...", flush=True)
    train_proposed_ssan(model, train_loader, val_loader=val_loader, epochs=epochs, lr=1e-3, protocol_name="Inter-Patient DS1")

    # 4. Evaluate Performance on DS2
    print("\n[*] Evaluating on independent AAMI DS2 test cohort...", flush=True)
    acc, f1, t_mean, report, metrics = evaluate_proposed_ssan(model, test_loader, bootstrap_samples=0)
    print(f"\n[+] DS2 Evaluation: Accuracy = {acc:.2f}% | Macro F1 = {f1:.2f}% | Average Timesteps = {t_mean:.2f}/10", flush=True)
    print(f"[+] Neuromorphic Workload: SOPs = {metrics['mean_sops']:.1f} ops/beat | Spike Sparsity = {metrics['mean_sparsity']:.2f}%", flush=True)
    print(f"[+] Clinical VEB Recall (Se_V) = {metrics['per_class']['VEB']['recall']:.2f}% | Precision (+P_V) = {metrics['per_class']['VEB']['precision']:.2f}%", flush=True)

    # 5. Save PyTorch Model Checkpoint
    models_dir = os.path.join(os.path.dirname(__file__), "..", "models")
    os.makedirs(models_dir, exist_ok=True)
    model_save_path = os.path.join(models_dir, "ssan_mitbih_model.pt")
    torch.save(model.state_dict(), model_save_path)
    print(f"\n[✔] Saved trained PyTorch model state_dict to '{model_save_path}'", flush=True)

    # 6. Export Quantized Weights to Hex for Verilog ($readmemh)
    hex_out_paths = [
        os.path.join(os.path.dirname(__file__), "..", "rtl", "model_classical_ssan_weights.hex"),
        os.path.join(os.path.dirname(__file__), "..", "model_classical_ssan_weights.hex")
    ]
    export_weights_to_verilog_hex(model, hex_out_paths, total_rom_depth=4096)

    print("\n" + "="*80)
    print("      TRAINING, MODEL SAVING & HEX EXPORT COMPLETED SUCCESSFULLY!")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()
