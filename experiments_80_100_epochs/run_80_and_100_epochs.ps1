$ErrorActionPreference = "Stop"
Write-Host "=================================================================="
Write-Host "  Running Optimized 80-Epoch & 100-Epoch SSAN V2.3 Training"
Write-Host "=================================================================="

python -u experiments_80_100_epochs/train_ssan_optimized_epochs.py --protocol intra --epochs-list 80 100
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

python src/export_compact_ssan_rtl_v23.py --ckpt experiments_80_100_epochs/epochs_80/compact_ssan_intra_v23_ep80_best.pt --out experiments_80_100_epochs/epochs_80/rtl_export
python src/export_compact_ssan_rtl_v23.py --ckpt experiments_80_100_epochs/epochs_100/compact_ssan_intra_v23_ep100_best.pt --out experiments_80_100_epochs/epochs_100/rtl_export

Write-Host "[+] Done! Best models, JSON metrics, CSV histories, and RTL weights saved."
