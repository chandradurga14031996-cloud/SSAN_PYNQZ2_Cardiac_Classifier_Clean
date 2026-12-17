#!/usr/bin/env python3
"""
Optimized 80-Epoch and 100-Epoch QAT Training Pipeline for CompactHardwareSSAN V2.3
==================================================================================
Runs independently inside experiments_80_100_epochs/ without altering original
verified V2.3 checkpoints, RTL, or paper bitstreams.

Key Speed & Accuracy Optimizations:
  1. Uses cached MIT-BIH split (experiments_80_100_epochs/cached_intra_split.npz)
     for <1s dataset startup (creates cache automatically if missing).
  2. Vectorized tensor mini-batching + BatchNorm-folded INT8 QAT pre-quantization
     once per step outside the 8-timestep loop (~37% faster CPU QAT).
  3. Linear LR Warmup (5 epochs) + CosineAnnealingLR decay.
  4. Tri-phase curriculum:
       - Phase 1 (0%..40% epochs): Float STBP exploration + light morphology jitter
       - Phase 2 (40%..80% epochs): Full STE INT8 QAT + light morphology jitter
       - Phase 3 (80%..100% epochs): Clean-waveform QAT polish (zero noise/jitter)
  5. Per-epoch validation using exact Integer DTC Hardware Simulator, saving:
       - compact_ssan_<proto>_v23_ep<N>_best.pt  (best validation INT-DTC score)
       - compact_ssan_<proto>_v23_ep<N>_last.pt  (final epoch weights)
       - compact_ssan_<proto>_v23_ep<N>_metrics.json
       - compact_ssan_<proto>_v23_ep<N>_history.csv
"""

import os
import sys
import csv
import json
import time
import copy
import math
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
)
from sklearn.model_selection import train_test_split

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXP_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from train_hardware_exact_ssan import (
    CompactHardwareSSAN,
    load_mitbih_all_records,
    run_integer_inference_batch,
    ste_int8_dynamic,
    ste_relu_uint8,
    DS1_RECORDS,
    DS2_RECORDS,
)

NUM_THREADS = min(6, os.cpu_count() or 6)
torch.set_num_threads(NUM_THREADS)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def augment_batch(xb, rb, apply_aug=True):
    """Vectorized morphology regularization preserving QRS & R-R semantics."""
    if not apply_aug:
        return xb, rb
    B = xb.size(0)
    shift_mask = torch.rand(B, device=xb.device) < 0.35
    if torch.any(shift_mask):
        left_mask = shift_mask & (torch.rand(B, device=xb.device) < 0.5)
        right_mask = shift_mask & (~left_mask)
        xb = xb.clone()
        if torch.any(left_mask):
            xb[left_mask] = torch.roll(xb[left_mask], shifts=-1, dims=-1)
        if torch.any(right_mask):
            xb[right_mask] = torch.roll(xb[right_mask], shifts=1, dims=-1)
    gain = torch.empty((B, 1, 1), device=xb.device).uniform_(0.94, 1.06)
    xb = xb * gain + torch.randn_like(xb) * 0.015
    rb = rb + torch.randn_like(rb) * 0.010
    return xb, rb


def cosine_warmup_lr(epoch, total_epochs, warmup_epochs, max_lr, min_lr):
    if epoch < warmup_epochs:
        return max_lr * float(epoch + 1) / float(max(1, warmup_epochs))
    progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def load_protocol_data(protocol="intra"):
    cache_path = os.path.join(EXP_ROOT, f"cached_{protocol}_split.npz")
    test_npz = os.path.join(REPO_ROOT, "pynq", f"mitbih_{protocol}_test.npz")
    d_test = np.load(test_npz)

    if os.path.exists(cache_path):
        c = np.load(cache_path)
        return (
            c["wf_fit"], c["rr_fit"], c["lbl_fit"],
            c["wf_val"], c["rr_val"], c["lbl_val"],
            d_test["hardware_packets"], d_test["labels"],
        )

    if protocol == "intra":
        test_keys = set(zip(d_test["record_ids"].tolist(), d_test["annotation_indices"].tolist()))
        all_recs = sorted(DS1_RECORDS + DS2_RECORDS)
        wf_all, rr_all, lbl_all, rec_all, ann_all = load_mitbih_all_records(all_recs)
        keep = np.array([(int(r), int(a)) not in test_keys for r, a in zip(rec_all, ann_all)])
        wf_tr, rr_tr, lbl_tr = wf_all[keep], rr_all[keep], lbl_all[keep]
        tr_idx, va_idx = train_test_split(np.arange(len(lbl_tr)), test_size=0.10, random_state=42, stratify=lbl_tr)
        wf_fit, rr_fit, lbl_fit = wf_tr[tr_idx], rr_tr[tr_idx], lbl_tr[tr_idx]
        wf_val, rr_val, lbl_val = wf_tr[va_idx], rr_tr[va_idx], lbl_tr[va_idx]
    else:
        wf1, rr1, lbl1, rec1, _ = load_mitbih_all_records(DS1_RECORDS)
        val_recs = {101, 108, 114, 119, 201, 205}
        is_val = np.array([int(r) in val_recs for r in rec1])
        wf_fit, rr_fit, lbl_fit = wf1[~is_val], rr1[~is_val], lbl1[~is_val]
        wf_val, rr_val, lbl_val = wf1[is_val], rr1[is_val], lbl1[is_val]

    np.savez(
        cache_path,
        wf_fit=wf_fit, rr_fit=rr_fit, lbl_fit=lbl_fit,
        wf_val=wf_val, rr_val=rr_val, lbl_val=lbl_val,
    )
    return (wf_fit, rr_fit, lbl_fit, wf_val, rr_val, lbl_val, d_test["hardware_packets"], d_test["labels"])


def fast_forward_train(model, wf, rr, use_qat=False):
    """Pre-quantizes Conv+BN QAT weights once per step outside the 8-timestep loop."""
    B = wf.size(0)
    dev = wf.device
    wf_q = wf + (torch.clamp(torch.round(wf * 16.0), -128.0, 127.0) / 16.0 - wf).detach()
    rr_q = rr + (torch.clamp(torch.round(rr * 16.0), -128.0, 127.0) / 16.0 - rr).detach()

    def prep_conv(conv, bn):
        if not use_qat:
            return conv.weight
        inv_std = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        w_eff = conv.weight * inv_std.view(-1, 1, 1)
        return ste_int8_dynamic(w_eff, 256.0) / inv_std.view(-1, 1, 1)

    wc1 = prep_conv(model.c1, model.bn1)
    wc2 = prep_conv(model.c2, model.bn2)
    wq = prep_conv(model.q_conv, model.q_bn)
    wk = prep_conv(model.k_conv, model.k_bn)
    wv = prep_conv(model.v_conv, model.v_bn)
    w_s1_rr = ste_int8_dynamic(model.s1_rr.weight, 256.0) if use_qat else model.s1_rr.weight
    w_s1_spk = ste_int8_dynamic(model.s1_spk.weight, 256.0) if use_qat else model.s1_spk.weight

    c1_map = model.mp1(model.bn1(F.conv1d(wf_q, wc1, model.c1.bias, padding=2)))
    s1_rr_cur = F.linear(rr_q, w_s1_rr)

    m1 = torch.zeros(B, 16, 90, device=dev)
    m2 = torch.zeros(B, 24, 45, device=dev)
    mq = torch.zeros(B, 16, 45, device=dev)
    mk = torch.zeros(B, 16, 45, device=dev)
    mv = torch.zeros(B, 24, 45, device=dev)
    m_ssa = torch.zeros(B, 24, 22, device=dev)
    m_s1 = torch.zeros(B, 2, device=dev)
    s1_accum = torch.zeros(B, 2, device=dev)
    spk_ssa_sum = torch.zeros(B, 528, device=dev)

    for _ in range(model.T_max):
        spk1, m1 = model.lif1(c1_map, m1)
        c2_map = model.mp2(model.bn2(F.conv1d(spk1, wc2, model.c2.bias, padding=1)))
        spk2, m2 = model.lif2(c2_map, m2)

        sq, mq = model.lif_q(model.q_bn(F.conv1d(spk2, wq, model.q_conv.bias)), mq)
        sk, mk = model.lif_k(model.k_bn(F.conv1d(spk2, wk, model.k_conv.bias)), mk)
        sv, mv = model.lif_v(model.v_bn(F.conv1d(spk2, wv, model.v_conv.bias)), mv)

        attn = torch.bmm(sq.transpose(1, 2), sk) / 16.0
        av = torch.bmm(attn, sv.transpose(1, 2)).transpose(1, 2)
        ssa_cur = model.mp_ssa(spk2 * 0.5 + av * 0.25 + model.ssa_bias)
        spk_ssa, m_ssa = model.lif_ssa(ssa_cur, m_ssa)

        flat_spk = spk_ssa.reshape(B, 528)
        spk_ssa_sum = spk_ssa_sum + flat_spk
        s1_cur = F.linear(flat_spk, w_s1_spk, model.s1_spk.bias) + s1_rr_cur
        spk_s1, m_s1 = model.s1_lif(s1_cur, m_s1)
        s1_accum = s1_accum + spk_s1

    s2_h_pre = model.s2_bn(model.s2_l1_spk(spk_ssa_sum) + model.s2_l1_rr(rr_q))
    s2_h = ste_relu_uint8(s2_h_pre, act_scale=16.0)
    s2_h = model.s2_drop(s2_h)
    w_s2_l2 = ste_int8_dynamic(model.s2_l2.weight, 256.0) if use_qat else model.s2_l2.weight
    logits = F.linear(s2_h, w_s2_l2, model.s2_l2.bias)
    return s1_accum, logits


def run_experiment(
    epochs,
    protocol,
    data_tuple,
    out_dir,
    batch_size=512,
    max_lr=3e-3,
    min_lr=2e-5,
    seed=42,
    warm_start=None,
):
    set_seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    wf_fit, rr_fit, lbl_fit, wf_val, rr_val, lbl_val, pkts_test, lbl_test = data_tuple

    X_fit = torch.tensor(wf_fit, dtype=torch.float32, device=device).unsqueeze(1)
    R_fit = torch.tensor(rr_fit, dtype=torch.float32, device=device)
    Y_fit = torch.tensor(lbl_fit, dtype=torch.long, device=device)
    pkts_val = np.clip(np.round(np.concatenate([wf_val, rr_val], axis=1) * 16.0), -128, 127).astype(np.int32)

    X_val_t = torch.tensor(wf_val, dtype=torch.float32, device=device).unsqueeze(1)
    R_val_t = torch.tensor(rr_val, dtype=torch.float32, device=device)

    model = CompactHardwareSSAN(T_max=8, early_exit_t=2, beta=0.875).to(device)
    if warm_start and os.path.exists(warm_start):
        model.load_state_dict(torch.load(warm_start, map_location=device))
        max_lr = min(max_lr, 8e-4)

    n_params = sum(p.numel() for p in model.parameters())

    if protocol == "intra":
        crit_s1 = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.15], device=device))
        crit_s2 = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.45, 1.30, 1.90], device=device), label_smoothing=0.01)
    else:
        crit_s1 = nn.CrossEntropyLoss(weight=torch.tensor([1.15, 1.0], device=device))
        crit_s2 = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.25, 1.15, 1.10], device=device), label_smoothing=0.03)

    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=5e-5)

    warmup_ep = 5
    qat_start_ep = 0 if warm_start else int(round(0.40 * epochs))
    polish_start_ep = int(round(0.80 * epochs))

    print(
        f"\n{'='*84}\n"
        f"  OPTIMIZED SSAN V2.3 | Protocol={protocol.upper()} | Epochs={epochs} | Device={device}\n"
        f"  Params={n_params:,} | Train={len(Y_fit):,} | Val={len(lbl_val):,} | Test={len(lbl_test):,}\n"
        f"  Schedule: Warmup={warmup_ep} | QAT starts Ep {qat_start_ep+1} | Clean Polish starts Ep {polish_start_ep+1}\n"
        f"{'='*84}",
        flush=True,
    )

    best_score = -1.0
    best_epoch = -1
    best_state = copy.deepcopy(model.state_dict())
    history = []
    N = len(Y_fit)
    t_run_start = time.time()

    for ep in range(epochs):
        t0 = time.time()
        lr_now = cosine_warmup_lr(ep, epochs, warmup_ep, max_lr, min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        use_qat = ep >= qat_start_ep
        apply_aug = ep < polish_start_ep

        model.train()
        perm = torch.randperm(N, device=device)
        tot_loss = 0.0
        n_batches = 0
        for start in range(0, N, batch_size):
            idx = perm[start : start + batch_size]
            xb, rb = augment_batch(X_fit[idx], R_fit[idx], apply_aug=apply_aug)
            yb = Y_fit[idx]
            y_s1 = (yb != 0).long()

            optimizer.zero_grad()
            s1_acc, s2_log = fast_forward_train(model, xb, rb, use_qat=use_qat)
            loss = 0.7 * crit_s1(s1_acc, y_s1) + 1.5 * crit_s2(s2_log, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tot_loss += float(loss.item())
            n_batches += 1

        avg_loss = tot_loss / max(1, n_batches)
        ep_sec = time.time() - t0

        run_int_eval = use_qat or ((ep + 1) % 5 == 0) or (ep == 0) or (ep == epochs - 1)
        val_flt_acc = val_flt_mf1 = val_int_acc = val_int_mf1 = val_avgt = float("nan")
        if run_int_eval:
            model.eval()
            with torch.no_grad():
                _, s2v = fast_forward_train(model, X_val_t, R_val_t, use_qat=use_qat)
                pv_flt = torch.argmax(s2v, dim=1).cpu().numpy()
                val_flt_acc = accuracy_score(lbl_val, pv_flt) * 100.0
                val_flt_mf1 = f1_score(lbl_val, pv_flt, average="macro", zero_division=0) * 100.0

            params = model.export_folded_integer_params()
            preds_val, steps_val, _, _ = run_integer_inference_batch(
                pkts_val, params, T_max=8, early_exit_t=2, use_dtc=True, dtc_thresh=2
            )
            val_int_acc = accuracy_score(lbl_val, preds_val) * 100.0
            val_int_mf1 = f1_score(lbl_val, preds_val, average="macro", zero_division=0) * 100.0
            val_avgt = float(np.mean(steps_val))

            score = 0.50 * val_int_acc + 0.50 * val_int_mf1
            marker = ""
            if score > best_score and (use_qat or best_epoch < 0):
                best_score = score
                best_epoch = ep + 1
                best_state = copy.deepcopy(model.state_dict())
                torch.save(best_state, os.path.join(out_dir, f"compact_ssan_{protocol}_v23_ep{epochs}_best.pt"))
                marker = "  <-- BEST"

            print(
                f"Ep {ep+1:3d}/{epochs} ({ep_sec:4.1f}s) | LR={lr_now:.2e} | Loss={avg_loss:.4f} | "
                f"FLT={val_flt_acc:.2f}/{val_flt_mf1:.2f} | INT-DTC={val_int_acc:.2f}/{val_int_mf1:.2f} AvgT={val_avgt:.2f}{marker}",
                flush=True,
            )

        history.append({
            "epoch": ep + 1, "lr": lr_now, "train_loss": avg_loss,
            "use_qat": int(use_qat), "aug": int(apply_aug),
            "val_flt_acc": "" if math.isnan(val_flt_acc) else round(val_flt_acc, 4),
            "val_flt_mf1": "" if math.isnan(val_flt_mf1) else round(val_flt_mf1, 4),
            "val_int_acc": "" if math.isnan(val_int_acc) else round(val_int_acc, 4),
            "val_int_mf1": "" if math.isnan(val_int_mf1) else round(val_int_mf1, 4),
            "val_avg_t": "" if math.isnan(val_avgt) else round(val_avgt, 4),
            "epoch_sec": round(ep_sec, 2),
        })

    total_train_sec = time.time() - t_run_start
    torch.save(model.state_dict(), os.path.join(out_dir, f"compact_ssan_{protocol}_v23_ep{epochs}_last.pt"))

    model.load_state_dict(best_state)
    model.eval()
    best_pt_path = os.path.join(out_dir, f"compact_ssan_{protocol}_v23_ep{epochs}_best.pt")
    torch.save(best_state, best_pt_path)

    params = model.export_folded_integer_params()
    preds_int, steps_int, sops_int, spar_int = run_integer_inference_batch(
        pkts_test, params, T_max=8, early_exit_t=2, use_dtc=True, dtc_thresh=2
    )
    acc = accuracy_score(lbl_test, preds_int) * 100.0
    mf1 = f1_score(lbl_test, preds_int, average="macro", zero_division=0) * 100.0
    pr, re, f1_c, _ = precision_recall_fscore_support(lbl_test, preds_int, labels=[0, 1, 2, 3], zero_division=0)
    cm = confusion_matrix(lbl_test, preds_int, labels=[0, 1, 2, 3])

    metrics = {
        "protocol": protocol, "epochs": epochs, "best_epoch": best_epoch,
        "total_params": n_params, "train_duration_sec": round(total_train_sec, 2),
        "acc": float(acc), "macro_f1": float(mf1),
        "f1_per_class": (f1_c * 100.0).tolist(),
        "pr_per_class": (pr * 100.0).tolist(),
        "re_per_class": (re * 100.0).tolist(),
        "cm": cm.tolist(),
        "avg_t": float(np.mean(steps_int)),
        "timestep_savings_pct": float((1.0 - np.mean(steps_int) / 8.0) * 100.0),
        "mean_sops": float(np.mean(sops_int)),
        "mean_sparsity": float(np.mean(spar_int)),
        "best_checkpoint": os.path.basename(best_pt_path),
    }

    with open(os.path.join(out_dir, f"compact_ssan_{protocol}_v23_ep{epochs}_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(out_dir, f"compact_ssan_{protocol}_v23_ep{epochs}_history.csv"), "w", newline="") as fc:
        w = csv.DictWriter(fc, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)

    print(
        f"\n[+] DONE {epochs}-EPOCH ({protocol.upper()}) in {total_train_sec:.1f}s | Best Epoch={best_epoch}\n"
        f"    Held-Out INT-DTC Test Acc={acc:.2f}% | Macro F1={mf1:.2f}% | AvgT={metrics['avg_t']:.2f}/8\n"
        f"    Saved: {best_pt_path}",
        flush=True,
    )
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=["intra", "inter"], default="intra")
    parser.add_argument("--epochs-list", nargs="+", type=int, default=[80, 100])
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warm-start", default=None, help="Optional .pt checkpoint to warm-start from")
    args = parser.parse_args()

    print(f"[*] Loading MIT-BIH {args.protocol.upper()} dataset (threads={NUM_THREADS}, device={device})...", flush=True)
    data_tuple = load_protocol_data(args.protocol)

    summary = {}
    for ep_n in args.epochs_list:
        sub_dir = os.path.join(EXP_ROOT, f"epochs_{ep_n}")
        m = run_experiment(
            epochs=ep_n, protocol=args.protocol, data_tuple=data_tuple, out_dir=sub_dir,
            batch_size=args.batch_size, max_lr=args.max_lr, seed=args.seed, warm_start=args.warm_start,
        )
        summary[f"epochs_{ep_n}"] = m

    sum_path = os.path.join(EXP_ROOT, f"comparison_{args.protocol}_80_100_summary.json")
    with open(sum_path, "w") as fs:
        json.dump(summary, fs, indent=2)
    print(f"[+] Saved combined summary -> {sum_path}", flush=True)


if __name__ == "__main__":
    main()
