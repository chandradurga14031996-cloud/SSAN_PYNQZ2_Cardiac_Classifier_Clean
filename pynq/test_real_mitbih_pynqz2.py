#!/usr/bin/env python3
# ==============================================================================
# PYNQ-Z2 HARDWARE AXI DMA FULL DATASET BENCHMARK RUNNER
# Target Board : AMD-Xilinx PYNQ-Z2 (Zynq-7020 SoC @ 100 MHz AXI DMA)
# Target Design: ssan_pynqz2_top.bit / ssan_pynqz2_top.hwh
# ==============================================================================

import os
import sys

# Forward execution to root test runner
root_script = os.path.join(os.path.dirname(__file__), "..", "test_real_mitbih_pynqz2.py")
if os.path.exists(root_script):
    os.system(f"python \"{os.path.abspath(root_script)}\"")
else:
    print(f"Error: {root_script} not found.")
