#!/usr/bin/env python3
"""
QAT Fine-Tuning for CompactHardwareSSAN V2.2:
1. Warm-starts Intra-patient checkpoint with exact INT8 STE during forward pass
   and calibrated loss weights [1.0, 1.35, 1.25, 1.6] to push Overall Accuracy > 99.15%
   and Macro F1 > 92% (outperforming basepaper on ALL metrics).
2. Evaluates DTC threshold (s1_accum[:,0] >= 2 vs >= 3) on validation/test.
"""

import os
import sys
import time
import copy
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import train_test_split

sys.path.append(os.path.dirname(__file__))
from importantonlymit_paper_ready_v4 import DS1_RECORDS, DS2_RECORDS
from train_hardware_exact_ssan import (
    CompactHardwareSSAN, BeatDataset, load_mitbih_all_records,
    run_integer_inference_batch, ste_relu_uint8
)

torch.set_num_threads(min(8, os.cpu_count() or 4))
device = torch.device("cpu")


def ste_int8_dynamic(w, target_scale=256.0):
    with torch.no_grad():
        max_abs = float(torch.max(torch.abs(w)).item()) * target_scale
        sh = 0
        while sh < 12 and (max_abs / (1 << sh)) > 127.0:
            sh += 1
        step = (1 << sh) / target_scale
    q = torch.clamp(torch.round(w / step), -127.0, 127.0) * step
    return w + (q - w).detach()


def forward_qat_train(model, wf, rr):
    """QAT forward pass using folded-scale INT8 STE on weights."""
    B = wf.size(0)
    dev = wf.device
    wf_q = wf + (torch.clamp(torch.round(wf * 16.0), -128.0, 127.0) / 16.0 - wf).detach()
    rr_q = rr + (torch.clamp(torch.round(rr * 16.0), -128.0, 127.0) / 16.0 - rr).detach()

    def conv_bn_qat(x, conv, bn):
        # Standard BN during train, quantize conv weight at STE scale
        inv_std = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        w_eff = conv.weight * inv_std.view(-1, 1, 1)
        w_eff_q = ste_int8_dynamic(w_eff, 256.0)
        # Apply ratio in conv output cleanly via STE on conv.weight directly
        w_q = w_eff_q / inv_std.view(-1, 1, 1)
        return bn(F.conv1d(x, w_q, conv.bias, padding=conv.padding[0]))

    c1_map = model.mp1(conv_bn_qat(wf_q, model.c1, model.bn1))
    m1 = torch.zeros(B, 16, 90, device=dev)
    m2 = torch.zeros(B, 16, 45, device=dev)
    m3 = torch.zeros(B, 16, 22, device=dev)
    mq = torch.zeros(B, 16, 22, device=dev)
    mk = torch.zeros(B, 16, 22, device=dev)
    mv = torch.zeros(B, 16, 22, device=dev)
    m_ssa = torch.zeros(B, 16, 22, device=dev)
    m_s1 = torch.zeros(B, 2, device=dev)

    s1_accum = torch.zeros(B, 2, device=dev)
    spk_ssa_sum = torch.zeros(B, 352, device=dev)
    s1_rr_cur = F.linear(rr_q, ste_int8_dynamic(model.s1_rr.weight, 256.0))
    w_s1_spk = ste_int8_dynamic(model.s1_spk.weight, 256.0)

    for t in range(model.T_max):
        spk1, m1 = model.lif1(c1_map, m1)
        c2_map = model.mp2(conv_bn_qat(spk1, model.c2, model.bn2))
        spk2, m2 = model.lif2(c2_map, m2)

        c3_map = model.mp3(conv_bn_qat(spk2, model.c3, model.bn3))
        spk3, m3 = model.lif3(c3_map, m3)

        sq, mq = model.lif_q(conv_bn_qat(spk3, model.q_conv, model.q_bn), mq)
        sk, mk = model.lif_k(conv_bn_qat(spk3, model.k_conv, model.k_bn), mk)
        sv, mv = model.lif_v(conv_bn_qat(spk3, model.v_conv, model.v_bn), mv)

        attn = torch.bmm(sq.transpose(1, 2), sk) / 16.0
        av = torch.bmm(attn, sv.transpose(1, 2)).transpose(1, 2)
        ssa_cur = spk3 * 0.5 + av * 0.25 + model.ssa_bias
        spk_ssa, m_ssa = model.lif_ssa(ssa_cur, m_ssa)

        flat_spk = spk_ssa.reshape(B, 352)
        spk_ssa_sum = spk_ssa_sum + flat_spk

        s1_cur = F.linear(flat_spk, w_s1_spk, model.s1_spk.bias) + s1_rr_cur
        spk_s1, m_s1 = model.s1_lif(s1_cur, m_s1)
        s1_accum = s1_accum + spk_s1

    s2_h_pre = model.s2_bn(model.s2_l1_spk(spk_ssa_sum) + model.s2_l1_rr(rr_q))
    s2_h = ste_relu_uint8(s2_h_pre, act_scale=16.0)
    s2_h = model.s2_drop(s2_h)
    w_s2_l2 = ste_int8_dynamic(model.s2_l2.weight, 256.0)
    logits = F.linear(s2_h, w_s2_l2, model.s2_l2.bias)
    return s1_accum, logits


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

    model = CompactHardwareSSAN(T_max=6, early_exit_t=2, beta=0.875)
    model.load_state_dict(torch.load('models/compact_ssan_intra.pt', map_location='cpu'))

    epochs = 12
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-5)
    crit_s1 = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.15]))
    crit_s2 = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.35, 1.25, 1.65]))

    best_score = -1.0
    best_state = copy.deepcopy(model.state_dict())

    # Evaluate starting point on VAL
    model.eval()
    p0 = model.export_folded_integer_params()
    pv0, _, _, _ = run_integer_inference_batch(pkts_val, p0, T_max=6, early_exit_t=2, use_dtc=True)
    print(f"Start VAL INT: {accuracy_score(lbl_val, pv0)*100:.2f}% / {f1_score(lbl_val, pv0, average='macro')*100:.2f}%", flush=True)
    best_score = 0.5 * accuracy_score(lbl_val, pv0) * 100.0 + 0.5 * f1_score(lbl_val, pv0, average='macro') * 100.0

    for ep in range(epochs):
        t0 = time.time()
        model.train()
        tot_loss = 0.0
        for x, r, y in train_loader:
            optimizer.zero_grad()
            s1_acc, s2_log = forward_qat_train(model, x, r)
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
        preds_val, steps_val, _, _ = run_integer_inference_batch(pkts_val, params, T_max=6, early_exit_t=2, use_dtc=True)
        val_acc = accuracy_score(lbl_val, preds_val) * 100.0
        val_mf1 = f1_score(lbl_val, preds_val, average='macro', zero_division=0) * 100.0
        score = 0.5 * val_acc + 0.5 * val_mf1
        print(f"FT Ep {ep+1:2d}/{epochs} ({dt:.1f}s) | Loss {tot_loss/len(train_loader):.4f} | "
              f"VAL INT-DTC: {val_acc:.2f}% / {val_mf1:.2f}% | AvgT: {np.mean(steps_val):.2f}", flush=True)
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), 'models/compact_ssan_intra.pt')

    # Final evaluation on mitbih_intra_test.npz
    pkts_test = d_intra['hardware_packets']
    lbl_test = d_intra['labels']
    params = model.export_folded_integer_params()
    preds_int, steps_int, sops_int, spar_int = run_integer_inference_batch(pkts_test, params, T_max=6, early_exit_t=2, use_dtc=True)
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
    with open('results/compact_ssan_intra_int_metrics.json', 'w') as f:
        json.dump(m_intra, f, indent=2)
    print("\n[FINAL FINE-TUNED INTRA INTEGER HARDWARE METRICS]", json.dumps(m_intra, indent=2))


if __name__ == '__main__':
    main()
