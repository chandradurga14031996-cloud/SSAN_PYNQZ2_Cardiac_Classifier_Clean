# Compact SSAN V2.3 — Optimized 80-Epoch & 100-Epoch Training Suite

This folder is completely isolated from the verified V2.3 hardware baseline (`models/compact_ssan_*_v23.pt` and `pynq/*.bit`), so existing paper/FPGA artifacts remain untouched.

## Folder Structure
- `train_ssan_optimized_epochs.py` — Optimized Tri-Phase QAT training script (pre-quantized Conv+BN weights per step, linear LR warmup + cosine decay, morphology jitter + noise regularization, and clean-waveform QAT polish).
- `run_80_and_100_epochs.ps1` — One-click launcher running **80 epochs**, **100 epochs**, and exporting the best `.pt` checkpoints into integer RTL `.hex`/`.vh` bundles.
- `cached_intra_split.npz` — Pre-extracted `72,466` fit / `8,052` val MIT-BIH split for `<1s` startup.
- `epochs_80/` — Saves `compact_ssan_<proto>_v23_ep80_best.pt`, `*_last.pt`, `*_metrics.json`, and `*_history.csv`.
- `epochs_100/` — Saves `compact_ssan_<proto>_v23_ep100_best.pt`, `*_last.pt`, `*_metrics.json`, and `*_history.csv`.

## Quick Run Commands

### Run both 80 and 100 epochs (Intra-patient, from scratch)
```powershell
python -u experiments_80_100_epochs/train_ssan_optimized_epochs.py --protocol intra --epochs-list 80 100
```

### Run warm-started 80/100 epochs from V2.3 checkpoint (faster convergence)
```powershell
python -u experiments_80_100_epochs/train_ssan_optimized_epochs.py --protocol intra --epochs-list 80 100 --warm-start models/compact_ssan_intra_v23.pt
```

### Run Inter-patient (DS1 -> DS2) 80 and 100 epochs
```powershell
python -u experiments_80_100_epochs/train_ssan_optimized_epochs.py --protocol inter --epochs-list 80 100
```

### Export Best Model Weights to Hardware Hex
```powershell
python src/export_compact_ssan_rtl_v23.py --ckpt experiments_80_100_epochs/epochs_100/compact_ssan_intra_v23_ep100_best.pt --out experiments_80_100_epochs/epochs_100/rtl_export
```

> **Measured Compute Note:** On this 12-thread CPU (`CUDA: False`), each full `72,466`-beat epoch takes `~142s–149s` (`~3.1 hours` for `80` epochs, `~3.9 hours` for `100` epochs). On an NVIDIA GPU (e.g., Colab T4/RTX), both runs finish in a few minutes.
