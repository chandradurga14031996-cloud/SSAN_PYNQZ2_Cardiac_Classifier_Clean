@echo off
title PYNQ-Z2 Neuromorphic SSAN Hardware Diagnostic Studio
cd /d "%~dp0"
echo ==============================================================================
echo        PYNQ-Z2 NEUROMORPHIC SSAN ACCELERATOR: HARDWARE DIAGNOSTIC STUDIO
echo ==============================================================================
echo [*] Launching Cardiac Classifier Studio UI...
echo [*] Target Hardware: AMD-Xilinx PYNQ-Z2 (Zynq-7020 SoC @ 100 MHz AXI DMA)
echo ==============================================================================
if exist "pynq\pynq_cardiac_classifier.py" (
    python pynq\pynq_cardiac_classifier.py
) else (
    python pynq_cardiac_classifier.py
)
pause
