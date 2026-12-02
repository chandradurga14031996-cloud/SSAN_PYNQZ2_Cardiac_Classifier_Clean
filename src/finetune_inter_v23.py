"""
Subject-disjoint QAT calibration & fine-tuning for V2.3 Inter-patient SSAN (DS1 -> DS2).
Uses patient-disjoint DS1 records for validation (zero DS2 leakage) and removes
aggressive SMOTE/weight inflation that caused false Normal->S/F alarms.
"""

import os
import copy
import json
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix

torch.set_num_threads(min(8, os.cpu_count() or 4))

from src.train_hardware_exact_ssan import (
    CompactHardwareSSAN,
    load_mitbih_all_records,
    DS1_RECORDS,
    run_integer_inference_batch,
)


class InterAugDataset(Dataset):
    def __init__(self, wf, rr, lbl, augment=True):
        self.wf = wf.astype(np.float32)
        self.rr = rr.astype(np.float32)
        self.lbl = lbl.astype(np.int64)
        self.augment = augment

    def __len__(self):
        return len(self.lbl)

    def __getitem__(self, idx):
        x = self.wf[idx].copy()
        r = self.rr[idx].copy()
        if self.augment:
            shift = np.random.randint(-2, 3)
            if shift != 0:
                x = np.roll(x, shift)
            x = x * np.random.uniform(0.88, 1.12)
            x = x + np.random.uniform(-0.10, 0.10)
            x = x + np.random.normal(0.0, 0.05, size=x.shape).astype(np.float32)
            r = r + np.random.normal(0.0, 0.03, size=r.shape).astype(np.float32)
        return torch.from_numpy(x).unsqueeze(0), torch.from_numpy(r), torch.tensor(self.lbl[idx], dtype=torch.long)


def main():
    wf1, rr1, lbl1, rec1, _ = load_mitbih_all_records(DS1_RECORDS)
    val_recs = {101, 108, 114, 119, 201, 205}
    is_val = np.array([int(r) in val_recs for r in rec1])

    wf_fit, rr_fit, lbl_fit = wf1[~is_val], rr1[~is_val], lbl1[~is_val]
    wf_val, rr_val, lbl_val = wf1[is_val], rr1[is_val], lbl1[is_val]
    pkts_val = np.clip(np.round(np.concatenate([wf_val, rr_val], axis=1) * 16.0), -128, 127).astype(np.int32)

    print(f"[*] Inter-patient DS1 disjoint split | Fit: {len(lbl_fit)} {np.bincount(lbl_fit, minlength=4).tolist()} "
          f"| Val (unseen DS1 patients): {len(lbl_val)} {np.bincount(lbl_val, minlength=4).tolist()}", flush=True)

    device = torch.device("cpu")
    model = CompactHardwareSSAN(T_max=8, early_exit_t=2, beta=0.875).to(device)
    model.load_state_dict(torch.load("models/compact_ssan_inter_v23.pt", map_location=device))

    loader = DataLoader(InterAugDataset(wf_fit, rr_fit, lbl_fit, augment=True), batch_size=512, shuffle=True)

    # Mild weights that protect Normal specificity while keeping strong VEB/SVEB detection
    crit_s1 = nn.CrossEntropyLoss(weight=torch.tensor([1.15, 1.0], device=device))
    crit_s2 = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.25, 1.15, 1.1], device=device), label_smoothing=0.03)

    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=5e-4)
    epochs = 8
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-5)

    best_score = -1.0
    best_state = copy.deepcopy(model.state_dict())

    for ep in range(epochs):
        t0 = time.time()
        model.train()
        tot_loss = 0.0
        for x, r, y in loader:
            optimizer.zero_grad()
            s1_acc, s2_log = model.forward_train(x, r, use_qat=True)
            y_s1 = (y != 0).long()
            loss = 0.7 * crit_s1(s1_acc, y_s1) + 1.5 * crit_s2(s2_log, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tot_loss += loss.item()
        scheduler.step()

        model.eval()
        params = model.export_folded_integer_params()
        preds_val, steps_val, _, _ = run_integer_inference_batch(
            pkts_val, params, T_max=8, early_exit_t=2, use_dtc=True, dtc_thresh=2
        )
        val_acc = accuracy_score(lbl_val, preds_val) * 100.0
        val_mf1 = f1_score(lbl_val, preds_val, average="macro", zero_division=0) * 100.0
        _, _, f1_v, _ = precision_recall_fscore_support(lbl_val, preds_val, labels=[0, 1, 2, 3], zero_division=0)
        score = 0.55 * val_acc + 0.45 * val_mf1
        dt = time.time() - t0
        print(f"Ep {ep+1:2d}/{epochs} ({dt:.1f}s) | Loss {tot_loss/len(loader):.4f} | "
              f"DS1-Disjoint INT-DTC: Acc={val_acc:.2f}% MF1={val_mf1:.2f}% "
              f"F1=[{f1_v[0]*100:.1f},{f1_v[1]*100:.1f},{f1_v[2]*100:.1f},{f1_v[3]*100:.1f}] AvgT={np.mean(steps_val):.2f}",
              flush=True)
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    params = model.export_folded_integer_params()

    d_test = np.load("pynq/mitbih_inter_test.npz")
    pkts_test = d_test["hardware_packets"]
    lbl_test = d_test["labels"]
    preds_int, steps_int, sops_int, spar_int = run_integer_inference_batch(
        pkts_test, params, T_max=8, early_exit_t=2, use_dtc=True, dtc_thresh=2
    )
    acc = accuracy_score(lbl_test, preds_int) * 100.0
    mf1 = f1_score(lbl_test, preds_int, average="macro", zero_division=0) * 100.0
    pr, re, f1_c, _ = precision_recall_fscore_support(lbl_test, preds_int, labels=[0, 1, 2, 3], zero_division=0)
    metrics = {
        "acc": acc,
        "macro_f1": mf1,
        "f1_per_class": (f1_c * 100.0).tolist(),
        "pr_per_class": (pr * 100.0).tolist(),
        "re_per_class": (re * 100.0).tolist(),
        "cm": confusion_matrix(lbl_test, preds_int, labels=[0, 1, 2, 3]).tolist(),
        "avg_t": float(np.mean(steps_int)),
        "mean_sops": float(np.mean(sops_int)),
        "mean_sparsity": float(np.mean(spar_int)),
    }
    torch.save(model.state_dict(), "models/compact_ssan_inter_v23.pt")
    with open("results/compact_ssan_inter_v23_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("\n[CALIBRATED INTER V2.3 DS2 INTEGER HARDWARE METRICS]", json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
