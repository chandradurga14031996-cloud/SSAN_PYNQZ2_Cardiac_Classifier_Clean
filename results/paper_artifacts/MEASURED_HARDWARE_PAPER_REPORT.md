# Publication-Ready Measured Hardware Report (PYNQ-Z2 @ 100 MHz)

Source hardware measurements: `AMD-Xilinx PYNQ-Z2 (Zynq-7020 xc7z020clg400-1 @ 100 MHz)`

## Intra-Patient Detailed Per-Class Sensitivity, Specificity, Precision, F1
| Class | Support | Precision | Recall (Sensitivity) | Specificity | F1-Score |
|---|---:|---:|---:|---:|---:|
| Normal (N) | 17,983 | 99.25% | 99.76% | 93.53% | **99.51%** |
| SVEB (S) | 544 | 93.44% | 86.40% | 99.83% | **89.78%** |
| VEB (V) | 1,388 | 98.55% | 97.69% | 99.89% | **98.12%** |
| Fusion (F) | 156 | 95.73% | 71.79% | 99.97% | **82.05%** |
| **Overall / Macro** | **20,071** | **Acc: 99.04%** | **Latency: 5.535 ms** | **Thru: 175.2 bps** | **92.36%** |

## Inter-Patient Detailed Per-Class Sensitivity, Specificity, Precision, F1 (DS1 -> DS2)
| Class | Support | Precision | Recall (Sensitivity) | Specificity | F1-Score |
|---|---:|---:|---:|---:|---:|
| Normal (N) | 44,198 | 96.11% | 96.68% | 68.20% | **96.39%** |
| SVEB (S) | 1,835 | 22.94% | 6.38% | 99.18% | **9.98%** |
| VEB (V) | 3,218 | 68.03% | 85.55% | 97.21% | **75.79%** |
| Fusion (F) | 388 | 0.48% | 0.77% | 98.74% | **0.59%** |
| **Overall / Macro** | **49,639** | **Acc: 91.87%** | **Latency: 4.866 ms** | **Thru: 198.6 bps** | **45.69%** |
