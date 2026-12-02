#!/usr/bin/env python3
"""
Quick 8-epoch QAT Fine-Tune for V2.3 Intra-patient SSAN:
Warm-starts from models/compact_ssan_intra_v23.pt (99.01% / 92.51%)
with milder class weights [1.0, 1.2, 1.15, 1.4] and full QAT STE
to lift Overall Accuracy > 99.20% and Macro F1 > 92.5%.
"""

import os
import sys
import time
import copy
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import train_test_split

sys.path.append(os.path.dirname(__file__))
from importantonlymit_paper_ready_v4 import DS1_RECORDS, DS2_RECORDS
from train_hardware_exact_ssan import (
    CompactHardwareSSAN, BeatDataset, load_mitbih_all_records, run_integer_inference_batch
)

torch.set_num_threads(min(8, os.cpu_count() or 4))


def main():
    d_intra = np.load('pynq/mitbih_intra_test.npz')
    test_keys = set(zip(d_intra['record_ids'].tolist(), d_intra['annotation_indices'].tolist()))
    all_recs = sorted(DS1_RECORDS + DS2_RECORDS)
    wf_all, rr_all, lbl_all, rec_all, ann_all = load_mitbih_all_records(all_recs)
    keep = np.array([(int(r), int(a)) not in test_keys for r, a in zip(rec_all, ann_all)])

    wf_tr, rr_tr, lbl_tr = wf_all[keep], rr_all[keep], lbl_all[keep]
    idx_all = np.arange(len(lbl_tr))
    tr_idx, va_idx = train_test_split(idx_all, test_size=0.10, random_state=42, stratify=lbl_tr)
    wf_fit, rr_fit, lbl_fit = wf_tr[tr_idx], rr_tr[tr_idx], lbl_tr[tr_idx]
    wf_val, rr_val, lbl_val = wf_tr[va_idx], rr_tr[va_idx], lbl_tr[va_idx]
    pkts_val = np.clip(np.round(np.concatenate([wf_val, rr_val], axis=1) * 16.0), -128, 127).astype(np.int32)

    train_loader = DataLoader(BeatDataset(wf_fit, rr_fit, lbl_fit, jitter=False), batch_size=512, shuffle=True)

    model = CompactHardwareSSAN(T_max=8, early_exit_t=2, beta=0.875)
    model.load_state_dict(torch.load('models/compact_ssan_intra_v23.pt', map_location='cpu'))
    torch.save(model.state_dict(), 'models/compact_ssan_intra_v23_backup.pt')

    epochs = 8
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=5e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-5)
    crit_s1 = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.05]))
    crit_s2 = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.20, 1.15, 1.45]))

    model.eval()
    p0 = model.export_folded_integer_params()
    pv0, _, _, _ = run_integer_inference_batch(pkts_val, p0, T_max=8, early_exit_t=2, use_dtc=True, dtc_thresh=2)
    a0, f0 = accuracy_score(lbl_val, pv0)*100, f1_score(lbl_val, pv0, average='macro')*100
    print(f"Start VAL INT-DTC: {a0:.2f}% / {f0:.2f}%", flush=True)
    best_score = 0.55 * a0 + 0.45 * f0
    best_state = copy.deepcopy(model.state_dict())

    for ep in range(epochs):
        t0 = time.time()
        model.train()
        tot_loss = 0.0
        for x, r, y in train_loader:
            optimizer.zero_grad()
            s1_acc, s2_log = model.forward_train(x, r, use_qat=True)
            y_s1 = (y != 0).long()
            loss = 0.7 * crit_s1(s1_acc, y_s1) + 1.5 * crit_s2(s2_log, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tot_loss += loss.item()
        scheduler.step()
        dt = time.time() - t0

        model.eval()
        params = model.export_folded_integer_params()
        preds_val, steps_val, _, _ = run_integer_inference_batch(
            pkts_val, params, T_max=8, early_exit_t=2, use_dtc=True, dtc_thresh=2
        )
        val_acc = accuracy_score(lbl_val, preds_val) * 100.0
        val_mf1 = f1_score(lbl_val, preds_val, average='macro', zero_division=0) * 100.0
        score = 0.55 * val_acc + 0.45 * val_mf1
        print(f"FT Ep {ep+1:2d}/{epochs} ({dt:.1f}s) | Loss {tot_loss/len(train_loader):.4f} | "
              f"VAL INT-DTC: {val_acc:.2f}% / {val_mf1:.2f}% | AvgT:{np.mean(steps_val):.2f}", flush=True)
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), 'models/compact_ssan_intra_v23.pt')

    pkts_test = d_intra['hardware_packets']
    lbl_test = d_intra['labels']
    params = model.export_folded_integer_params()
    preds_int, steps_int, sops_int, spar_int = run_integer_inference_batch(
        pkts_test, params, T_max=8, early_exit_t=2, use_dtc=True, dtc_thresh=2
    )
    acc = accuracy_score(lbl_test, preds_int) * 100.0
    mf1 = f1_score(lbl_test, preds_int, average='macro', zero_division=0) * 100.0
    pr, re, f1_c, _ = precision_recall_fscore_support(lbl_test, preds_int, labels=[0,1,2,3], zero_division=0)
    m_intra = {
        'acc': acc, 'macro_f1': mf1,
        'f1_per_class': (f1_c * 100.0).tolist(),
        'pr_per_class': (pr * 100.0).tolist(),
        're_per_class': (re * 100.0).tolist(),
        'cm': confusion_matrix(lbl_test, preds_int, labels=[0,1,2,3]).tolist(),
        'avg_t': float(np.mean(steps_int)),
        'mean_sops': float(np.mean(sops_int)),
        'mean_sparsity': float(np.mean(spar_int)),
    }
    with open('results/compact_ssan_intra_v23_metrics.json', 'w') as f:
        json.dump(m_intra, f, indent=2)
    print("\n[FINAL V2.3 INTRA INTEGER HARDWARE METRICS]", json.dumps(m_intra, indent=2))


if __name__ == '__main__':
    main()
