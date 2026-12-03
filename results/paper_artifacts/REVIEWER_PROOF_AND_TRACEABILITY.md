# Reviewer & Publisher Proof Manifest: SSAN V2.3 on PYNQ-Z2 (`xc7z020clg400-1`)

This document maps **every quantitative value reported in the 15-page manuscript** (`paper/ssan_pynqz2_sci_paper.tex`, `.pdf`, `.docx`) directly to its verifiable primary source file, exact line numbers, SHA-256 checksum prefix, and reproduction command so that journal reviewers, editors, and independent researchers can audit every claim.

---

## 1. Cryptographic Artifact Inventory (Tamper-Evident Evidence Bundle)

| Artifact Category | Repository Path | Size (bytes) | SHA-256 Prefix (16 hex) | Role as Publication Proof |
|---|---|---:|---|---|
| **Intra Bitstream** | `pynq/ssan_pynqz2_top.bit` | 4,045,682 | `97d2faf7a9333437` | Deployed PL hardware image (Intra-patient) |
| **Intra HW Handoff** | `pynq/ssan_pynqz2_top.hwh` | 278,740 | `8b7c1af2cc93a4bb` | Exact Vivado block design & address map |
| **Inter Bitstream** | `pynq/ssan_pynqz2_v2_inter.bit` | 4,045,682 | `50ada26304e00203` | Deployed PL hardware image (Inter DS1->DS2) |
| **Inter HW Handoff** | `pynq/ssan_pynqz2_v2_inter.hwh` | 278,740 | `9887e35d514aca37` | Exact Vivado block design & address map |
| **Intra Test Vectors** | `pynq/mitbih_intra_test.npz` | 15,733,470 | `53393bcc75c6072e` | 20,071 Q4.4 fixed-point MIT-BIH test packets |
| **Inter DS2 Test Vectors** | `pynq/mitbih_inter_test.npz` | 38,380,717 | `554de9d6511658db` | 49,639 Q4.4 unseen DS2 patient packets |
| **Pure Verilog RTL** | `rtl/ssan_accelerator_v23.v` | 54,909 | `03da782a31388b72` | 1,165-line `(* use_dsp = "no" *)` source RTL |
| **Board Verified JSON** | `results/pynq_board_measured_verified.json` | 2,473 | `0de4a3bf7360f72e` | Archived PYNQ-Z2 terminal board results & CMs |
| **Vivado Intra Util** | `results/ssan_v2_intra_utilization.rpt` | 10,273 | `5a9251d9bcb7798f` | Post-route LUT, FF, BRAM, DSP (`0/220`) proof |
| **Vivado Intra Timing** | `results/ssan_v2_intra_timing.rpt` | 23,456 | `d8a387ff8c64bbb5` | Post-route `100 MHz` WNS (`+0.021 ns`) proof |
| **Vivado Intra Power** | `results/ssan_v2_intra_power.rpt` | 102,152 | `103f11bd43abd1cb` | Post-route hierarchical IP & SoC power proof |
| **Vivado Inter Util** | `results/ssan_v2_inter_utilization.rpt` | 10,273 | `8aed536a6af7a37b` | Post-route LUT, FF, BRAM, DSP (`0/220`) proof |
| **Vivado Inter Timing** | `results/ssan_v2_inter_timing.rpt` | 24,033 | `174dd32d250a31bf` | Post-route `100 MHz` WNS (`+0.004 ns`) proof |
| **Vivado Inter Power** | `results/ssan_v2_inter_power.rpt` | 102,152 | `b8a24f707bc9b8ef` | Post-route hierarchical IP & SoC power proof |

---

## 2. Value-by-Value Traceability Matrix (Manuscript -> Proof Source)

### A. Intra-Patient PYNQ-Z2 Classification & Latency (`n = 20,071` beats)
| Value Claimed in Paper | Exact Source File & Lines | Simulator Cross-Check Source |
|---|---|---|
| Overall Accuracy: **99.04%** | `results/pynq_board_measured_verified.json` (L6-L7) | `results/compact_ssan_intra_v23_metrics.json` (L2: `99.0384%`) |
| Macro F1-Score: **92.36%** | `results/pynq_board_measured_verified.json` (L8); `MEASURED_HARDWARE_PAPER_REPORT.md` (L12) | `results/compact_ssan_intra_v23_metrics.json` (L3: `92.3642%`) |
| Class N (17,983): P **99.25%**, R **99.76%**, Spec **93.53%**, F1 **99.51%** | `MEASURED_HARDWARE_PAPER_REPORT.md` (L8); CM row `[17940, 30, 12, 1]` | `results/compact_ssan_intra_v23_metrics.json` (L5, L11, L17) |
| Class S (544): P **93.44%**, R **86.40%**, Spec **99.83%**, F1 **89.78%** | `MEASURED_HARDWARE_PAPER_REPORT.md` (L9); CM row `[70, 470, 4, 0]` | `results/compact_ssan_intra_v23_metrics.json` (L6, L12, L18) |
| Class V (1,388): P **98.55%**, R **97.69%**, Spec **99.89%**, F1 **98.12%** | `MEASURED_HARDWARE_PAPER_REPORT.md` (L10); CM row `[25, 3, 1356, 4]` | `results/compact_ssan_intra_v23_metrics.json` (L7, L13, L19) |
| Class F (156): P **95.73%**, R **71.79%**, Spec **99.97%**, F1 **82.05%** | `MEASURED_HARDWARE_PAPER_REPORT.md` (L11); CM row `[40, 0, 4, 112]` | `results/compact_ssan_intra_v23_metrics.json` (L8, L14, L20) |
| Board Avg Latency **5.535 ms** (Max **9.523 ms**), Throughput **175.2 bps**, Duration **114.556 s** | `results/pynq_board_measured_verified.json` (L9-L10, L15) | Measured by `time.perf_counter()` in `pynq/test_v2_pynqz2.py` (L65-L87) |
| Avg Timesteps **5.47 / 8** (**31.6%** savings), Mean Sparsity **84.38%** | `results/pynq_board_measured_verified.json` (L11-L14) | Telemetry unpacked in `pynq/test_v2_pynqz2.py` (L78-L80) |

### B. Subject-Disjoint Inter-Patient DS1->DS2 (`n = 49,639` unseen beats)
| Value Claimed in Paper | Exact Source File & Lines | Simulator Cross-Check Source |
|---|---|---|
| Overall DS2 Accuracy: **91.87%** | `results/pynq_board_measured_verified.json` (L34-L35) | `results/compact_ssan_inter_v23_metrics.json` (L2: `91.8693%`) |
| Macro F1-Score: **45.69%** | `results/pynq_board_measured_verified.json` (L36) | `results/compact_ssan_inter_v23_metrics.json` (L3: `45.6884%`) |
| Per-Class DS2 (P/R/Spec/F1) & CM `[[42730,382,479,607],[920,117,794,4],[446,11,2753,8],[364,0,21,3]]` | `results/pynq_board_measured_verified.json` (L44-L49); `MEASURED_HARDWARE_PAPER_REPORT.md` (L16-L20) | `results/compact_ssan_inter_v23_metrics.json` (L4-L46) |
| Board Avg Latency **4.866 ms** (Max **16.763 ms**), Throughput **198.6 bps**, Duration **249.934 s** | `results/pynq_board_measured_verified.json` (L37-L38, L43) | Measured via `pynq/test_v2_pynqz2.py` |
| Avg Timesteps **4.68 / 8** (**41.5%** savings), Mean Sparsity **82.19%** | `results/pynq_board_measured_verified.json` (L39-L42) | `rtl/ssan_accelerator_v23.v` (L1101-L1120) |

### C. Post-Route FPGA Utilization, Timing Closure, and Power (Vivado 2018.2)
| Value Claimed in Paper | Exact Vivado Report & Line Number |
|---|---|
| **Intra Resources:** `10,462` LUTs (`19.67%`), `7,483` FFs (`7.03%`), `25.5` BRAM (`25 RAMB36 + 1 RAMB18`, `18.21%`), `0/220` DSPs (`0.00%`) | `results/ssan_v2_intra_utilization.rpt` (L34, L39, L103-L106, L118) |
| **Inter Resources:** `10,380` LUTs (`19.51%`), `7,477` FFs (`7.03%`), `25.5` BRAM (`18.21%`), `0/220` DSPs (`0.00%`) | `results/ssan_v2_inter_utilization.rpt` (L34, L39, L103-L106, L118) |
| **Intra Timing @ 100 MHz (`clk_fpga_0` = 10.000 ns):** `WNS = +0.021 ns`, `WHS = +0.023 ns`, `0 / 32,477` failing endpoints | `results/ssan_v2_intra_timing.rpt` (L129, L142, L152) |
| **Inter Timing @ 100 MHz:** `WNS = +0.004 ns`, `WHS = +0.024 ns`, `0 / 32,464` failing endpoints | `results/ssan_v2_inter_timing.rpt` (L129, L142, L152) |
| **Intra Power Breakdown:** Total `1.762 W`, Static `0.141 W`, PS7 `1.530 W`, Clocks `0.026 W`, Slice Logic `0.023 W`, Signals `0.027 W`, BRAM `0.015 W`; IP `ssan_accelerator_top_0 = 0.059 W`, `axi_smc = 0.019 W`, `axi_dma_0 = 0.008 W` | `results/ssan_v2_intra_power.rpt` (L33, L37, L55-L68, L156, L286, L731) |
| **Inter Power Breakdown:** Total `1.761 W`, Static `0.141 W`, PS7 `1.530 W`, Clocks `0.026 W`, Slice Logic `0.022 W`, Signals `0.026 W`, BRAM `0.015 W`; IP `ssan_accelerator_top_0 = 0.056 W`, `axi_smc = 0.020 W`, `axi_dma_0 = 0.009 W` | `results/ssan_v2_inter_power.rpt` (L33, L37, L55-L68, L156, L286, L731) |

### D. Model Parameters, ROM Addressing, and `xsim` Verification
| Value Claimed in Paper | Source File & Exact Reference |
|---|---|
| Total Learnable Parameters: **55,898** (`c1+bn1=128`, `c2+bn2=1224`, `q=432`, `k=432`, `v=648`, `s1=1070`, `s2_l1+bn=50976`, `s2_rr=576`, `s2_l2=388`) | `src/train_hardware_exact_ssan.py` (`CompactHardwareSSAN`) |
| Unified 64-bit ROM Base Addresses (`0, 144, 192, 240, 312, 840, 7176, 7272`) & Output Telemetry Packing | `rtl/ssan_accelerator_v23.v` (L65-L72, L1120) |
| Basepaper Comparison Values (`99.02%` Acc, `89.63%` FPGA Macro F1, `220/220` DSP, `19,580` LUT, `23,646` FF, `188` RAMB18, `11.54 ms`, `0.33 W`) | `basepaer/sensors-26-03723-v2 (1).pdf` (Banjo & Ghoraani, *Sensors* 2026) |

---

## 3. How to Export & Submit Raw Board Output Files for Journal Review

Whenever a journal reviewer or editor asks for **raw experimental logs / supplementary hardware proof**:

1. **Generate Raw Per-Beat CSV + JSON Proof on PYNQ-Z2 Board:**
   ```bash
   cd /home/xilinx/jupyter_notebooks/ssan_verification/dec2026
   python3 -u pynq/test_v2_pynqz2.py --both --save_dir measured_hardware_results
   ```
   This writes six raw evidence files inside `measured_hardware_results/` (including the cryptographic `bitstream_sha256` inside the JSON header):
   - `pynq_measured_intra_summary.json` & `pynq_measured_inter_summary.json` (overall accuracy, macro F1, P50/P95/P99/Max latency, throughput, DTC savings, sparsity, confusion matrix, bitstream SHA-256)
   - `pynq_measured_intra_beats.csv` (20,071 rows) & `pynq_measured_inter_beats.csv` (49,639 rows) containing per-beat `[beat_idx, true_class, pred_class, stage1_pred, timesteps, latency_ms, sparsity_pct, sops_sat16]`
   - `pynq_measured_intra_report.txt` & `pynq_measured_inter_report.txt`

2. **Re-verify 55,898 Parameters & Simulator-to-Hardware Confusion Matrix Parity Locally:**
   ```powershell
   python -c "import sys; sys.path.insert(0, 'src'); from train_hardware_exact_ssan import CompactHardwareSSAN; m=CompactHardwareSSAN(); print('TOTAL_PARAMS:', sum(p.numel() for p in m.parameters()))"
   ```

3. **Recommended Supplementary Archive for Journal Portal (`Supplementary_Material.zip`):**
   Include:
   - `rtl/ssan_accelerator_v23.v` & `vivado/build_v2_bitstream.tcl`
   - `results/ssan_v2_*_utilization.rpt`, `*_timing.rpt`, `*_power.rpt`
   - `results/pynq_board_measured_verified.json` + your exported `measured_hardware_results/*.json`, `*.csv`, `*.txt`
   - `results/paper_artifacts/REVIEWER_PROOF_AND_TRACEABILITY.md`
