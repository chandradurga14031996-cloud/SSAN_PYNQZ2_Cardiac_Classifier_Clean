# Vivado 2018.2 Step-by-Step Implementation & Cross-Check Guide

This guide lets you **cross-check every stage** of the Compact Hardware SSAN V2.3 FPGA build — either by opening the pre-built project locally or regenerating it cleanly from Git in **Vivado 2018.2** (GUI or TCL).

---

## Option A: Cross-Check Existing Built Project in Vivado 2018.2 GUI (Instant)

1. Launch **Vivado 2018.2** and open:
   * **Intra-patient**: `vivado/ssan_v2_proj_intra/ssan_v2_proj.xpr`
   * **Inter-patient**: `vivado/ssan_v2_proj_inter/ssan_v2_proj.xpr`
2. Inspect each implementation stage in **Flow Navigator**:
   * **IP Integrator -> Open Block Design** (`ssan_pynqz2_bd.bd`):
     * Verify `processing_system7_0` (`FCLK_CLK0 = 100 MHz`, `M_AXI_GP0`, `S_AXI_HP0`)
     * Verify `axi_dma_0` (`32-bit` MM2S / S2MM, Scatter/Gather disabled)
     * Verify `ssan_accelerator_top_0` AXI4-Stream (`s_axis` <- `M_AXIS_MM2S`, `m_axis` -> `S_AXIS_S2MM`, `clk <- FCLK_CLK0`, `rst_n <- peripheral_aresetn`)
   * **Synthesis -> Open Synthesized Design -> Report Utilization** to confirm RTL synthesis uses Block RAM + LUTRAM and `0` DSPs.
   * **Implementation -> Open Implemented Design**:
     * **Report Timing Summary**: Confirm `clk_fpga_0` (`10.000 ns`, `100 MHz`) shows **`0` failing endpoints** (`WNS = +0.021 ns` Intra, `WNS = +0.004 ns` Inter; `All user specified timing constraints are met`).
     * **Report Utilization**: Confirm `DSPs = 0 / 220`, `Block RAM Tile = 25.5 / 140 (18.21%)`, `Slice LUTs ~ 19.6%`, `Slice Registers ~ 7.03%`.
     * **Report Power**: Confirm `ssan_accelerator_top_0` dynamic power (`0.059 W` Intra / `0.056 W` Inter) and total on-chip power (`1.762 W` Intra / `1.761 W` Inter).

---

## Option B: Reproduce Step-by-Step from Fresh `git clone`

### Step 1: Export Quantized Weights & `xsim` Golden Vectors
*(Already checked into `rtl/` for Intra-patient. To switch weights between Intra and Inter before building:)*

```powershell
# Intra-patient weights (99.04% Acc / 92.36% Macro F1)
python src/export_compact_ssan_rtl_v23.py --ckpt models/compact_ssan_intra_v23.pt --npz pynq/mitbih_intra_test.npz

# Or Inter-patient weights (91.87% Acc on DS2)
python src/export_compact_ssan_rtl_v23.py --ckpt models/compact_ssan_inter_v23.pt --npz pynq/mitbih_inter_test.npz
```

Generated files in `rtl/`:
* [ssan_weights_64.hex](rtl/ssan_weights_64.hex) (`8192 x 64-bit` ROM loaded via `$readmemh`)
* [ssan_params.vh](rtl/ssan_params.vh) (layer shifts, biases, Conv1 & S1_RR weights)
* [xsim_test_vectors.hex](rtl/xsim_test_vectors.hex) & [xsim_expected.txt](rtl/xsim_expected.txt) (`80` balanced test beats)

### Step 2: Bit-Exact RTL Behavioral Simulation (`xsim`)
Cross-check RTL against the Python integer hardware simulator across 80 beats:

```powershell
cd rtl
C:\Xilinx\Vivado\2018.2\bin\xvlog.bat -i . ssan_accelerator_v23.v tb_ssan_accelerator_v2.v
C:\Xilinx\Vivado\2018.2\bin\xelab.bat tb_ssan_accelerator_v2 -s ssan_v23_sim
C:\Xilinx\Vivado\2018.2\bin\xsim.bat ssan_v23_sim -runall
cd ..
```
Expected result:
* `Class Matches   : 80 / 80`
* `Timestep Matches: 80 / 80`

### Step 3A: Step-by-Step Interactive Vivado GUI Project Creation
Create the `.xpr` project and Block Design **without** running synthesis yet, then execute each step manually in the GUI:

```powershell
C:\Xilinx\Vivado\2018.2\bin\vivado.bat -mode batch -source vivado/build_v2_bitstream.tcl -tclargs intra create_only
```
Then open `vivado/ssan_v2_proj_intra/ssan_v2_proj.xpr` in Vivado 2018.2 GUI and step through:
1. **Run Simulation -> Run Behavioral Simulation** (`tb_ssan_accelerator_v2`)
2. **Open Block Design -> Validate Design** (F6)
3. **Run Synthesis** (`synth_1`)
4. **Run Implementation** (`impl_1` — preconfigured with `Performance_ExplorePostRoutePhysOpt`)
5. **Open Implemented Design -> Report Timing Summary / Utilization / Power**
6. **Generate Bitstream**
7. **File -> Export -> Export Hardware** (or copy `.bit` + `.hwh` to `pynq/`)

### Step 3B: One-Command Full Batch Build (TCL)
Runs Steps 3A.2–3A.7 automatically and updates `results/ssan_v2_*` and `pynq/ssan_pynqz2_*`:

```powershell
# Intra-patient bitstream -> pynq/ssan_pynqz2_v2_intra.{bit,hwh} & pynq/ssan_pynqz2_top.{bit,hwh}
C:\Xilinx\Vivado\2018.2\bin\vivado.bat -mode batch -source vivado/build_v2_bitstream.tcl -tclargs intra

# Inter-patient bitstream -> pynq/ssan_pynqz2_v2_inter.{bit,hwh}
C:\Xilinx\Vivado\2018.2\bin\vivado.bat -mode batch -source vivado/build_v2_bitstream.tcl -tclargs inter
```

---

## Step 4: Deploy & Test on PYNQ-Z2 Board

Copy these 5 files from `pynq/` + the test `.npz` dataset(s) to your PYNQ-Z2 board (e.g., `/home/xilinx/jupyter_notebooks/ssan_verification/dec2026/`):
* `ssan_pynqz2_top.bit` & `ssan_pynqz2_top.hwh` *(Intra-patient)*
* `ssan_pynqz2_v2_inter.bit` & `ssan_pynqz2_v2_inter.hwh` *(Inter-patient)*
* `test_v2_pynqz2.py`
* `mitbih_intra_test.npz` / `mitbih_inter_test.npz`

Run on the PYNQ-Z2 Linux terminal:
```bash
cd /home/xilinx/jupyter_notebooks/ssan_verification/dec2026 && python3 test_v2_pynqz2.py --both
```
