# Compact Hardware SSAN V2.3 Accelerator on AMD-Xilinx PYNQ-Z2

Hardware-exact, **0-DSP** Verilog RTL implementation of a Compact Spiking Self-Attention Network (SSAN V2.3) with Dynamic Timestep Controller (DTC) for real-time MIT-BIH ECG arrhythmia classification on the **AMD-Xilinx PYNQ-Z2 (Zynq-7020 / `xc7z020clg400-1` @ 100 MHz)**.

## Verified Performance vs. Basepaper (*Sensors 2026*)

| Metric | Basepaper (FPGA) | **V2.3 Intra (`mitbih_intra_test.npz`, 20,071 beats)** | **V2.3 Inter (`mitbih_inter_test.npz`, 49,639 beats)** |
|---|---:|---:|---:|
| **Parameters** | `65,539` | **`55,898`** | **`55,898`** |
| **Overall Accuracy** | `99.02%` *(Inter Sec 4.8: `89.31%`)* | **`99.04%`** (`99.038%`) | **`91.87%`** |
| **Macro F1-Score** | `89.63%` *(GPU: `91.10%`)* | **`92.36%`** | `45.69%` |
| **Normal / SVEB / VEB / Fusion F1** | `99.34 / 88.61 / 96.42 / 74.16%` | **`99.51 / 89.78 / 98.12 / 82.05%`** | `96.39 / 9.98 / 75.79 / 0.59%` |
| **DSP48E1 Used (`220` avail)** | `220` (`100%`) | **`0` (`0.00%`)** | **`0` (`0.00%`)** |
| **Slice LUTs (`53,200` avail)** | `19,580` (`36.80%`) | **`10,462` (`19.67%`)** | **`10,380` (`19.51%`)** |
| **Slice Flip-Flops (`106,400` avail)** | `23,646` (`22.22%`) | **`7,483` (`7.03%`)** | **`7,477` (`7.03%`)** |
| **Block RAM Tiles (`140` avail)** | `188 RAMB18` (`67.14%`) | **`25.5` (`18.21%`)** | **`25.5` (`18.21%`)** |
| **Accelerator IP Power / Total Power** | `0.33 W` / `2.02 W` | **`0.059 W` / `1.762 W`** | **`0.056 W` / `1.761 W`** |
| **100 MHz Timing Closure (`WNS`)** | `—` | **`+0.021 ns` (`0` failing)** | **`+0.004 ns` (`0` failing)** |

*(Model accuracy & F1 verified via exact integer hardware simulator matching Vivado `xsim` `80/80` beats; resource/timing/power from Vivado 2018.2 post-route reports.)*

---

## Repository Structure

```text
SSAN_PYNQZ2_Cardiac_Classifier_Clean/
├── rtl/
│   ├── ssan_accelerator_v23.v        # 0-DSP timing-closed V2.3 RTL (AXI4-Stream, BRAM + LUTRAM)
│   ├── ssan_params.vh                # Quantized shifts, biases, Conv1 & S1_RR tables
│   ├── ssan_weights_64.hex           # 8192 x 64-bit ROM weights loaded into Block RAM
│   ├── tb_ssan_accelerator_v2.v      # 80-beat bit-exact AXI4-Stream testbench
│   ├── xsim_test_vectors.hex         # Golden 186-word INT32 test vectors
│   └── xsim_expected.txt             # Expected (class, timestep, sops, sparsity) from Python sim
├── vivado/
│   └── build_v2_bitstream.tcl        # Reproducible Vivado 2018.2 project & bitstream build (full or create_only)
├── src/
│   ├── train_hardware_exact_ssan.py  # Hardware-exact QAT SSAN V2.3 trainer + integer simulator
│   ├── finetune_qat_v23.py           # Intra-patient QAT fine-tuning
│   ├── finetune_inter_v23.py         # Subject-disjoint Inter-patient QAT calibration (DS1 -> DS2)
│   └── export_compact_ssan_rtl_v23.py# Exports .pt checkpoint -> .hex, .vh, xsim golden vectors
├── models/
│   ├── compact_ssan_intra_v23.pt     # Trained Intra-patient checkpoint (55,898 params)
│   └── compact_ssan_inter_v23.pt     # Calibrated Inter-patient checkpoint (55,898 params)
├── pynq/
│   ├── ssan_pynqz2_top.bit/.hwh      # Primary Intra-patient PYNQ-Z2 bitstream
│   ├── ssan_pynqz2_v2_intra.bit/.hwh # Intra-patient bitstream copy
│   ├── ssan_pynqz2_v2_inter.bit/.hwh # Inter-patient PYNQ-Z2 bitstream
│   ├── mitbih_intra_test.npz         # 20,071 MIT-BIH test beats (Intra)
│   ├── mitbih_inter_test.npz         # 49,639 MIT-BIH DS2 test beats (Inter)
│   └── test_v2_pynqz2.py             # PYNQ-Z2 AXI DMA hardware benchmark script
├── results/
│   ├── compact_ssan_intra_v23_metrics.json
│   ├── compact_ssan_inter_v23_metrics.json
│   ├── ssan_v2_intra_{utilization,timing,power}.rpt
│   └── ssan_v2_inter_{utilization,timing,power}.rpt
└── VIVADO_STEP_BY_STEP.md            # Step-by-step Vivado 2018.2 GUI/TCL cross-check guide
```

---

## Quick Start

### 1. Deploy & Test on PYNQ-Z2 Board (Inference Only)
Copy `pynq/ssan_pynqz2_top.{bit,hwh}`, `pynq/ssan_pynqz2_v2_inter.{bit,hwh}`, `pynq/test_v2_pynqz2.py`, `pynq/mitbih_intra_test.npz`, and `pynq/mitbih_inter_test.npz` to your PYNQ-Z2 board folder, then run:

```bash
python3 test_v2_pynqz2.py --both
```

### 2. Cross-Check or Rebuild in Vivado 2018.2
See [VIVADO_STEP_BY_STEP.md](VIVADO_STEP_BY_STEP.md) for full instructions on:
* Opening `vivado/ssan_v2_proj_intra/ssan_v2_proj.xpr` or creating a fresh project step-by-step (`vivado -mode batch -source vivado/build_v2_bitstream.tcl -tclargs intra create_only`)
* Running `xsim` `80 / 80` bit-exact verification (`tb_ssan_accelerator_v2.v`)
* Running batch synthesis, implementation, report export, and `.bit` / `.hwh` generation
