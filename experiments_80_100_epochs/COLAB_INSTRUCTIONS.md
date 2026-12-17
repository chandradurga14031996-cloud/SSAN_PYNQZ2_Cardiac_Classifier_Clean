# Google Colab GPU Training Guide — Optimized 80 & 100 Epochs

Run this to train `CompactHardwareSSAN` V2.3 for **80 epochs** and **100 epochs** on a free Colab GPU (T4/L4) in a few minutes and automatically download the saved `.pt` models, `.json` metrics, `.csv` histories, and FPGA `.hex` weights.

---

## Step 1: Open Google Colab & Enable GPU
1. Open [Google Colab](https://colab.research.google.com/) and create a **New Notebook**.
2. Go to **Runtime $\rightarrow$ Change runtime type $\rightarrow$ T4 GPU** (or L4/A100) $\rightarrow$ **Save**.

---

## Step 2: Upload the Project (Choose Option A or Option B)

### Option A — Upload via Google Drive or GitHub (Recommended)
Run this in Cell 1:
```python
from google.colab import drive
drive.mount('/content/drive')

# Option 1: If you uploaded the project folder to Drive/SSAN_PYNQZ2_Cardiac_Classifier_Clean
%cd /content/drive/MyDrive/SSAN_PYNQZ2_Cardiac_Classifier_Clean
```
OR if you pushed your repo to GitHub:
```bash
!git clone <YOUR_GITHUB_REPO_URL>
%cd SSAN_PYNQZ2_Cardiac_Classifier_Clean
```

### Option B — Direct Upload Compact Bundle (`COLAB_UPLOAD_BUNDLE.zip`)
If you do NOT want to upload the full `dataset/` folder, generate a compact zip on your PC (or upload `experiments_80_100_epochs/`, `src/train_hardware_exact_ssan.py`, `src/importantonlymit_paper_ready_v4.py`, `src/export_compact_ssan_rtl_v23.py`, and `pynq/mitbih_*.npz`):
```python
from google.colab import files
uploaded = files.upload()  # Upload your zip

!unzip -q *.zip -d /content/ssan_exp
%cd /content/ssan_exp
```

---

## Step 3: Verify GPU is Active (Cell 2)
```python
import torch
print("PyTorch:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

---

## Step 4: Run Optimized 80-Epoch & 100-Epoch Training (Cell 3)

### Intra-Patient Benchmark (80 & 100 epochs from scratch):
```bash
!python -u experiments_80_100_epochs/train_ssan_optimized_epochs.py --protocol intra --epochs-list 80 100
```

### (Optional) Inter-Patient DS1 $\rightarrow$ DS2 (80 & 100 epochs):
```bash
!python -u experiments_80_100_epochs/train_ssan_optimized_epochs.py --protocol inter --epochs-list 80 100
```

### (Optional) Warm-Start QAT Fine-Tuning from Existing V2.3 Checkpoint:
```bash
!python -u experiments_80_100_epochs/train_ssan_optimized_epochs.py --protocol intra --epochs-list 80 100 --warm-start models/compact_ssan_intra_v23.pt
```

---

## Step 5: Export Trained Models to Hardware RTL Weights (Cell 4)
```bash
!python src/export_compact_ssan_rtl_v23.py \
  --ckpt experiments_80_100_epochs/epochs_80/compact_ssan_intra_v23_ep80_best.pt \
  --out  experiments_80_100_epochs/epochs_80/rtl_export \
  --npz  pynq/mitbih_intra_test.npz

!python src/export_compact_ssan_rtl_v23.py \
  --ckpt experiments_80_100_epochs/epochs_100/compact_ssan_intra_v23_ep100_best.pt \
  --out  experiments_80_100_epochs/epochs_100/rtl_export \
  --npz  pynq/mitbih_intra_test.npz
```

---

## Step 6: Package & Download Saved Models + Results (Cell 5)
```python
!zip -r trained_models_80_100_epochs.zip \
    experiments_80_100_epochs/epochs_80 \
    experiments_80_100_epochs/epochs_100 \
    experiments_80_100_epochs/comparison_intra_80_100_summary.json

from google.colab import files
files.download("trained_models_80_100_epochs.zip")
```

### What Gets Saved Automatically
- `epochs_80/compact_ssan_intra_v23_ep80_best.pt` (Best validation INT-DTC checkpoint)
- `epochs_80/compact_ssan_intra_v23_ep80_last.pt` (Final epoch 80 weights)
- `epochs_80/compact_ssan_intra_v23_ep80_metrics.json` (Accuracy, Macro F1, Per-class P/R/F1, Confusion Matrix, DTC `avg_t`, `mean_sparsity`, `mean_sops`)
- `epochs_80/compact_ssan_intra_v23_ep80_history.csv` (Epoch-by-epoch LR, loss, float & INT-DTC metrics)
- `epochs_100/compact_ssan_intra_v23_ep100_best.pt` (+ `_last.pt`, `_metrics.json`, `_history.csv`)
- `comparison_intra_80_100_summary.json` (Side-by-side summary of 80 vs. 100 epochs)
