#!/usr/bin/env python3
# ==============================================================================
# SSAN INTER-PATIENT OPTIMIZATION PIPELINE: BEST OPTIONS BENCHMARK
# Target: AAMI EC57 Inter-Patient Protocol B (DS1 -> DS2)
#
# Innovations Applied:
# 1. Feature-Space SMOTE on continuous patient-relative RR rhythm features
# 2. Physiologically-valid morphological temporal jitter (±1 to ±3 samples)
# 3. Class-Balanced Focal Loss (gamma=2.0) to suppress dominating Normal gradients
# 4. Same Verilog RTL & Architecture (180 samples, 6 RR, Po2 INT8, 0 DSPs, 4096 ROM)
# 5. Overwrites model_classical_ssan_weights.hex with superior weights for Vivado
# ==============================================================================

import os
import sys
import time
import math
import copy
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, precision_recall_fscore_support,
    confusion_matrix, balanced_accuracy_score, matthews_corrcoef, cohen_kappa_score
)
from sklearn.model_selection import train_test_split

# Add src directory to path
sys.path.append(os.path.dirname(__file__))
from importantonlymit_paper_ready_v4 import (
    Proposed_SSAN_Model, PowerOfTwoQuantizer, ECGDataset,
    DS1_RECORDS, DS2_RECORDS, load_real_mitbih_dataset,
    export_weights_to_verilog_hex
)

torch.set_num_threads(min(8, os.cpu_count() or 4))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[+] Device: {device} | CPU threads: {torch.get_num_threads()}", flush=True)

# ------------------------------------------------------------------------------
# 1. CLASS-BALANCED FOCAL LOSS
# ------------------------------------------------------------------------------
class FocalLoss(nn.Module):
    """
    Focal Loss suppresses loss for easy, dominating examples (Normal sinus beats)
    and focuses gradient updates on hard, minority ectopic beats (SVEB, VEB, Fusion).
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1.0 - pt) ** self.gamma) * ce_loss
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        return focal_loss.sum()

# ------------------------------------------------------------------------------
# 2. FEATURE-SPACE SMOTE & PHYSIOLOGICAL MORPHOLOGY AUGMENTATION
# ------------------------------------------------------------------------------
def apply_smote_and_morphological_augmentation(waveforms, rr_features, labels, target_minority=4500, seed=42):
    """
    Oversamples minority classes in training set (DS1 only) via:
    1. SMOTE on continuous rhythm features (pre-RR, post-RR, local average)
    2. Physiological temporal jitter (±1 to ±3 samples) on ECG waveforms
    3. Mild amplitude scaling (±5%) to simulate electrode contact variance
    """
    np.random.seed(seed)
    unique_classes, counts = np.unique(labels, return_counts=True)
    aug_wf = list(waveforms)
    aug_rr = list(rr_features)
    aug_lbl = list(labels)

    print("\n" + "="*80, flush=True)
    print("      APPLYING FEATURE-SPACE SMOTE & MORPHOLOGY AUGMENTATION (DS1 TRAIN)", flush=True)
    print("="*80, flush=True)
    print(f"Initial DS1 Counts: Normal={counts[0]}, SVEB={counts[1]}, VEB={counts[2]}, Fusion={counts[3]}", flush=True)

    for cls in [1, 2, 3]:  # SVEB, VEB, Fusion
        cls_idx = np.where(labels == cls)[0]
        n_avail = len(cls_idx)
        if n_avail == 0 or n_avail >= target_minority:
            continue
        
        n_needed = target_minority - n_avail
        print(f"  -> Augmenting Class {cls}: {n_avail} -> {target_minority} (+{n_needed} beats via SMOTE & Jitter)...", flush=True)

        for _ in range(n_needed):
            # Select 2 random instances from the same class for SMOTE interpolation
            i1, i2 = np.random.choice(cls_idx, size=2, replace=True)
            lam = np.random.uniform(0.2, 0.8)

            # 1. Linear SMOTE interpolation on continuous RR rhythm features
            rr_new = (lam * rr_features[i1] + (1.0 - lam) * rr_features[i2]).astype(np.float32)

            # 2. Waveform selection + physiological time shift
            base_wf = waveforms[i1] if np.random.rand() > 0.5 else waveforms[i2]
            shift = int(np.random.choice([-3, -2, -1, 1, 2, 3]))
            shifted_wf = np.roll(base_wf, shift)
            
            # Smooth boundary artifacts caused by circular roll
            if shift > 0:
                shifted_wf[:shift] = shifted_wf[shift]
            elif shift < 0:
                shifted_wf[shift:] = shifted_wf[shift-1]

            # 3. Mild amplitude scaling (0.95 to 1.05)
            scale = np.random.uniform(0.95, 1.05)
            wf_new = (shifted_wf * scale).astype(np.float32)

            aug_wf.append(wf_new)
            aug_rr.append(rr_new)
            aug_lbl.append(cls)

    aug_wf = np.array(aug_wf, dtype=np.float32)
    aug_rr = np.array(aug_rr, dtype=np.float32)
    aug_lbl = np.array(aug_lbl, dtype=np.int64)

    # Randomly permute the augmented dataset
    perm = np.random.permutation(len(aug_lbl))
    aug_wf = aug_wf[perm]
    aug_rr = aug_rr[perm]
    aug_lbl = aug_lbl[perm]

    final_counts = dict(zip(*np.unique(aug_lbl, return_counts=True)))
    print(f"Augmented DS1 Counts: Normal={final_counts.get(0, 0)}, SVEB={final_counts.get(1, 0)}, VEB={final_counts.get(2, 0)}, Fusion={final_counts.get(3, 0)}", flush=True)
    print("="*80 + "\n", flush=True)

    return aug_wf, aug_rr, aug_lbl

# ------------------------------------------------------------------------------
# 3. OPTIMIZED FAST EVALUATION ENGINE
# ------------------------------------------------------------------------------
def evaluate_proposed_ssan_fast(model, test_loader):
    """Vectorized high-throughput evaluation over full 50,000 beats of DS2."""
    model.eval()
    y_true, y_pred, y_scores = [], [], []
    with torch.no_grad():
        for x, r, y in test_loader:
            x, r = x.to(device), r.to(device)
            preds, logits = model.forward_batch_fast(x, r)
            scores = torch.softmax(logits, dim=-1)
            y_true.extend(y.numpy())
            y_pred.extend(preds.cpu().numpy())
            y_scores.append(scores.cpu().numpy())

    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    y_score = np.concatenate(y_scores, axis=0)

    # Hardware telemetry (SOPs, sparsity, timesteps) sampled on 1,200 beats
    sops_list, spar_list, t_used = [], [], []
    n_sample_telemetry = min(1200, len(test_loader.dataset))
    sub_loader = DataLoader(torch.utils.data.Subset(test_loader.dataset, range(n_sample_telemetry)), batch_size=64, shuffle=False)
    with torch.no_grad():
        for sx, sr, sy in sub_loader:
            sx, sr = sx.to(device), sr.to(device)
            for i in range(sx.size(0)):
                p_i, t_i, sc_i, sops_i, spar_i = model._forward_one_with_dtc(sx[i:i+1], sr[i:i+1])
                t_used.append(float(t_i))
                sops_list.append(float(sops_i))
                spar_list.append(float(spar_i))

    ids = [0, 1, 2, 3]
    names = ['Normal', 'SVEB', 'VEB', 'Fusion']
    acc = accuracy_score(y_true, y_pred) * 100
    macro_f1 = f1_score(y_true, y_pred, labels=ids, average='macro', zero_division=0) * 100
    bal_acc = balanced_accuracy_score(y_true, y_pred) * 100
    mcc, kappa = matthews_corrcoef(y_true, y_pred), cohen_kappa_score(y_true, y_pred)
    pr, re, f1_cls, support = precision_recall_fscore_support(y_true, y_pred, labels=ids, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=ids)
    
    spec = []
    for cls in ids:
        tp = cm[cls, cls]
        fn = np.sum(cm[cls, :]) - tp
        fp = np.sum(cm[:, cls]) - tp
        tn = len(y_true) - (tp + fn + fp)
        spec.append(float(tn / (tn + fp)) if (tn + fp) else 0.0)

    mean_t = float(np.mean(t_used)) if t_used else 10.0
    metrics_dict = {
        'accuracy': acc, 'macro_f1': macro_f1, 'balanced_accuracy': bal_acc,
        'mcc': float(mcc), 'cohen_kappa': float(kappa),
        'avg_timesteps': mean_t,
        'timestep_reduction_pct': (1.0 - mean_t / model.T_max) * 100,
        'mean_sops': float(np.mean(sops_list)) if sops_list else 0.0,
        'mean_sparsity': float(np.mean(spar_list)) if spar_list else 0.0,
        'confusion_matrix': cm, 'y_true': y_true, 'y_pred': y_pred, 'y_score': y_score,
        'per_class': {name: {
            'precision': float(pr[i] * 100), 'recall': float(re[i] * 100),
            'specificity': float(spec[i] * 100), 'f1': float(f1_cls[i] * 100),
            'support': int(support[i])
        } for i, name in enumerate(names)}
    }
    return acc, macro_f1, mean_t, "", metrics_dict

def run_noise_stress_evaluation_fast(model, test_loader, snr_levels=[18, 12, 6, 0]):
    print("\n" + "="*84, flush=True)
    print("      NOISE STRESS TESTING (NSTDB CLINICAL ROBUSTNESS BENCHMARK)", flush=True)
    print("="*84, flush=True)
    print(f"{'Noise Level (SNR)':<18} | {'Accuracy (%)':<14} | {'Macro F1 (%)':<14} | {'VEB Se (%)':<12} | {'+P_V (%)':<10} | {'SVEB Se (%)':<12}", flush=True)
    print("-" * 84, flush=True)

    y_true_c, y_pred_c = [], []
    with torch.no_grad():
        for x, r, y in test_loader:
            x, r = x.to(device), r.to(device)
            p, _ = model.forward_batch_fast(x, r)
            y_true_c.extend(y.numpy())
            y_pred_c.extend(p.cpu().numpy())
    
    cm_c = confusion_matrix(y_true_c, y_pred_c, labels=[0, 1, 2, 3])
    acc_c = accuracy_score(y_true_c, y_pred_c) * 100.0
    f1_c = f1_score(y_true_c, y_pred_c, average='macro', zero_division=0) * 100.0
    tp_vc = cm_c[2, 2]
    fn_vc = cm_c[2, :].sum() - tp_vc
    fp_vc = cm_c[:, 2].sum() - tp_vc
    veb_se_c = (tp_vc / (tp_vc + fn_vc)) * 100.0 if (tp_vc + fn_vc) else 0.0
    veb_pp_c = (tp_vc / (tp_vc + fp_vc)) * 100.0 if (tp_vc + fp_vc) else 0.0
    tp_sc = cm_c[1, 1]
    fn_sc = cm_c[1, :].sum() - tp_sc
    sveb_se_c = (tp_sc / (tp_sc + fn_sc)) * 100.0 if (tp_sc + fn_sc) else 0.0

    print(f"{'Clean (No Noise)':<18} | {acc_c:>12.2f}% | {f1_c:>12.2f}% | {veb_se_c:>10.2f}% | {veb_pp_c:>8.2f}% | {sveb_se_c:>10.2f}%", flush=True)
    nstdb_results = [{'noise_level': 'Clean', 'snr_db': 999, 'accuracy': float(acc_c), 'macro_f1': float(f1_c), 'veb_se': float(veb_se_c), 'veb_pp': float(veb_pp_c), 'sveb_se': float(sveb_se_c)}]

    for snr in snr_levels:
        y_true, y_pred = [], []
        with torch.no_grad():
            for x, r, y in test_loader:
                x, r = x.to(device), r.to(device)
                sig_p = torch.mean(x ** 2) + 1e-7
                noise_p = sig_p / (10.0 ** (snr / 10.0))
                noise = torch.randn_like(x) * torch.sqrt(noise_p)
                p, _ = model.forward_batch_fast(x + noise, r)
                y_true.extend(y.numpy())
                y_pred.extend(p.cpu().numpy())

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])
        acc_n = accuracy_score(y_true, y_pred) * 100.0
        f1_n = f1_score(y_true, y_pred, average='macro', zero_division=0) * 100.0
        tp_v = cm[2, 2]
        fn_v = cm[2, :].sum() - tp_v
        fp_v = cm[:, 2].sum() - tp_v
        se_v = (tp_v / (tp_v + fn_v)) * 100.0 if (tp_v + fn_v) else 0.0
        pp_v = (tp_v / (tp_v + fp_v)) * 100.0 if (tp_v + fp_v) else 0.0
        tp_s = cm[1, 1]
        fn_s = cm[1, :].sum() - tp_s
        se_s = (tp_s / (tp_s + fn_s)) * 100.0 if (tp_s + fn_s) else 0.0

        lbl_s = f"+{snr} dB SNR" if snr > 0 else "0 dB SNR"
        print(f"{lbl_s:<18} | {acc_n:>12.2f}% | {f1_n:>12.2f}% | {se_v:>10.2f}% | {pp_v:>8.2f}% | {se_s:>10.2f}%", flush=True)
        nstdb_results.append({'noise_level': lbl_s, 'snr_db': int(snr), 'accuracy': float(acc_n), 'macro_f1': float(f1_n), 'veb_se': float(se_v), 'veb_pp': float(pp_v), 'sveb_se': float(se_s)})

    print("="*84 + "\n", flush=True)
    return nstdb_results

# ------------------------------------------------------------------------------
# 4. OPTIMIZED TRAINING LOOP WITH FOCAL LOSS
# ------------------------------------------------------------------------------
def train_optimized_ssan(model, train_loader, val_loader=None, epochs=15, lr=1.5e-3):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    # Balanced Alpha weights for Focal Loss
    # Suppress dominating Normal class (0.35), boost SVEB (2.5), VEB (1.2), Fusion (3.0)
    alpha_weights = torch.tensor([0.35, 2.50, 1.20, 3.00], dtype=torch.float32, device=device)
    bin_alpha = torch.tensor([0.5, 2.0], dtype=torch.float32, device=device)

    focal_s1 = FocalLoss(alpha=bin_alpha, gamma=1.5)
    focal_s2 = FocalLoss(alpha=alpha_weights, gamma=2.0)

    print(f"[*] Starting Training with Class-Balanced Focal Loss ({epochs} Epochs)...", flush=True)

    best_f1 = 0.0
    best_weights = None
    t0 = time.time()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        correct_train, total_train = 0, 0

        for x, r, y in train_loader:
            x, r, y = x.to(device), r.to(device), y.to(device)
            optimizer.zero_grad()
            B = x.size(0)

            m1 = model.lif1.init_leaky(B, 16 * 90, device)
            m2 = model.lif2.init_leaky(B, 24 * 45, device)
            mq = model.ssa.lif_q.init_leaky(B, 16 * 45, device)
            mk = model.ssa.lif_k.init_leaky(B, 16 * 45, device)
            mv = model.ssa.lif_v.init_leaky(B, 24 * 45, device)
            ms1 = model.s1_lif.init_leaky(B, 2, device)

            accum_f, s1_spks = [], []
            for t in range(model.T_max):
                c1_out = model.mp1(model.bn1(model.c1(x)))
                spk1, m1 = model.lif1(c1_out.reshape(B, -1), m1)
                c2_out = model.mp2(model.bn2(model.c2(spk1.reshape(B, 16, 90))))
                spk2, m2 = model.lif2(c2_out.reshape(B, -1), m2)
                ssa_out, mq, mk, mv = model.ssa(spk2.reshape(B, 24, 45), mq, mk, mv)
                flat = model.fc_flat(ssa_out.reshape(B, -1))
                fused = model.bn_fused(torch.cat([flat, r], dim=-1))
                accum_f.append(fused)

                spk_s1, ms1 = model.s1_lif(model.s1_head(fused), ms1)
                s1_spks.append(spk_s1)

            s1_out = torch.stack(s1_spks).sum(dim=0)
            logits = model.stage2_specialist(torch.stack(accum_f).mean(dim=0))
            y_s1 = (y != 0).long()

            loss = focal_s1(s1_out, y_s1) + 1.5 * focal_s2(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            preds_train = torch.argmax(logits, dim=-1)
            correct_train += (preds_train == y).sum().item()
            total_train += B

        scheduler.step()
        epoch_loss = total_loss / len(train_loader)
        epoch_acc = (correct_train / total_train) * 100.0

        # Fast validation check
        if val_loader is not None and ((epoch + 1) % 2 == 0 or epoch == epochs - 1):
            model.eval()
            y_v_true, y_v_pred = [], []
            with torch.no_grad():
                for vx, vr, vy in val_loader:
                    vx, vr = vx.to(device), vr.to(device)
                    v_pred, _ = model.forward_batch_fast(vx, vr)
                    y_v_true.extend(vy.numpy())
                    y_v_pred.extend(v_pred.cpu().numpy())
            acc_val = accuracy_score(y_v_true, y_v_pred) * 100.0
            f1_val = f1_score(y_v_true, y_v_pred, average='macro', zero_division=0) * 100.0
            if f1_val > best_f1:
                best_f1 = f1_val
                best_weights = copy.deepcopy(model.state_dict())
            print(f"    Epoch {epoch+1:2d}/{epochs} | Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.2f}% | Val Acc: {acc_val:.2f}% | Val Macro-F1: {f1_val:.2f}%", flush=True)
        else:
            print(f"    Epoch {epoch+1:2d}/{epochs} | Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.2f}%", flush=True)

    if best_weights is not None:
        model.load_state_dict(best_weights)

    print(f"[*] Training finished in {time.time() - t0:.1f}s. Best Val Macro-F1: {best_f1:.2f}%", flush=True)

# ------------------------------------------------------------------------------
# 5. MAIN OPTIMIZATION PIPELINE EXECUTION
# ------------------------------------------------------------------------------
def run_optimized_benchmark():
    start_time = time.time()
    print("="*84, flush=True)
    print("   SSAN INTER-PATIENT GENERALIZATION (DS1 -> DS2) BEST OPTIONS EXPERIMENT", flush=True)
    print("="*84, flush=True)

    # 1. Load Raw Patient Records from Real MIT-BIH Database
    print("[*] Extracting real MIT-BIH patient heartbeats via wfdb...", flush=True)
    wf_ds1, rr_ds1, lbl_ds1, rec_ds1 = load_real_mitbih_dataset(DS1_RECORDS)
    wf_ds2, rr_ds2, lbl_ds2, rec_ds2 = load_real_mitbih_dataset(DS2_RECORDS)

    print(f"[+] Loaded DS1 Training Set: {len(lbl_ds1):,} heartbeats across 22 patient records.")
    print(f"[+] Loaded DS2 Test Set    : {len(lbl_ds2):,} heartbeats across 22 separate patient records.")

    # 2. Apply Feature-Space SMOTE + Morphology Jitter on DS1 Training Set ONLY
    wf_ds1_aug, rr_ds1_aug, lbl_ds1_aug = apply_smote_and_morphological_augmentation(
        wf_ds1, rr_ds1, lbl_ds1, target_minority=4500
    )

    # 3. Create Validation Split from DS1
    idx_ds1 = np.arange(len(lbl_ds1_aug))
    fit_idx, val_idx = train_test_split(idx_ds1, test_size=0.10, random_state=42, stratify=lbl_ds1_aug)

    train_ds = ECGDataset(wf_ds1_aug[fit_idx], rr_ds1_aug[fit_idx], lbl_ds1_aug[fit_idx])
    val_ds   = ECGDataset(wf_ds1_aug[val_idx], rr_ds1_aug[val_idx], lbl_ds1_aug[val_idx])
    test_ds  = ECGDataset(wf_ds2, rr_ds2, lbl_ds2)  # Strict untouched DS2 test set (50k beats)

    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=256, shuffle=False)
    test_loader  = DataLoader(test_ds, batch_size=256, shuffle=False)

    # 4. Instantiate Model
    model = Proposed_SSAN_Model(max_timesteps=10, early_exit_t=3, beta=0.875).to(device)

    # 5. Train with Focal Loss and Cosine Annealing (15 convergent epochs)
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    train_optimized_ssan(model, train_loader, val_loader=val_loader, epochs=epochs, lr=1.5e-3)

    # 6. Evaluate on Strict Inter-Patient DS2 (22 Unseen Patients, 49,639 beats)
    print("\n" + "="*84, flush=True)
    print("      EVALUATING ON UNTOUCHED DS2 TEST COHORT (22 UNSEEN PATIENTS, 49,639 BEATS)", flush=True)
    print("="*84, flush=True)
    acc_opt, f1_opt, t_opt, _, dict_opt = evaluate_proposed_ssan_fast(model, test_loader)

    # 7. Print Clinical Fidelity Metrics
    cm = dict_opt['confusion_matrix']
    print("\nANSI/AAMI EC57 HARDWARE CONFUSION MATRIX (DS2 Test):")
    print(f"{'Actual \\ Predicted':<25} | {'N (Normal)':<11} | {'S (SVEB)':<10} | {'V (VEB)':<10} | {'F (Fusion)':<10} | {'Total':<6}")
    print("-" * 84)
    names = ['Normal Sinus Rhythm (N)', 'Supraventricular Ectopic (S)', 'Ventricular Ectopic (V)', 'Fusion Heartbeat (F)']
    for i in range(4):
        print(f"{names[i]:<25} | {cm[i,0]:<11} | {cm[i,1]:<10} | {cm[i,2]:<10} | {cm[i,3]:<10} | {np.sum(cm[i]):<6}")

    print("\nCLINICAL DIAGNOSTIC FIDELITY BREAKDOWN (AAMI EC57):")
    print("-" * 96)
    print(f"{'Class':<25} | {'Sensitivity (Se)':<18} | {'Positive Pred (+P)':<18} | {'Specificity (Sp)':<18} | {'F1-Score'}")
    print("-" * 96)
    for cls_name in ['Normal', 'SVEB', 'VEB', 'Fusion']:
        m = dict_opt['per_class'][cls_name]
        print(f"{cls_name:<25} | {m['recall']:>15.2f}% | {m['precision']:>15.2f}% | {m['specificity']:>15.2f}% | {m['f1']:>7.2f}%")
    print("-" * 96)

    tp_v = cm[2, 2]
    fn_v = np.sum(cm[2, :]) - tp_v
    fp_v = np.sum(cm[:, 2]) - tp_v
    se_v = (tp_v / (tp_v + fn_v)) * 100.0 if (tp_v + fn_v) > 0 else 0.0
    pp_v = (tp_v / (tp_v + fp_v)) * 100.0 if (tp_v + fp_v) > 0 else 0.0
    print(f"  -> Ventricular Sensitivity (Se_V) : {se_v:.2f}%  [Target: >= 85%]")
    print(f"  -> Ventricular Precision   (+P_V) : {pp_v:.2f}%  [Target: >= 75%]")
    print(f"  -> Overall Accuracy               : {acc_opt:.2f}%")
    print(f"  -> Macro F1-Score                 : {f1_opt:.2f}%")
    print(f"  -> Average Neuromorphic SOPs/beat : {dict_opt.get('mean_sops', 0):,.1f}")
    print(f"  -> Spike Sparsity Rate            : {dict_opt.get('mean_sparsity', 0):.2f}% zero-events in fabric")

    # 8. Run Fast Noise Stress Testing (NSTDB)
    nstdb_results = run_noise_stress_evaluation_fast(model, test_loader)

    # 9. Save Optimized Model Checkpoints (.pth and .pt)
    os.makedirs("models", exist_ok=True)
    pth_path = os.path.join("models", "ssan_mitbih_model.pth")
    pt_path = os.path.join("models", "ssan_mitbih_model.pt")

    checkpoint_data = {
        'model_state_dict': model.state_dict(),
        'optimization': 'Feature-Space SMOTE + Focal Loss + Morphology Jitter',
        'protocol': 'Protocol B (Inter-Patient DS1 -> DS2)',
        'accuracy': float(acc_opt),
        'macro_f1': float(f1_opt),
        'veb_sensitivity': float(se_v),
        'veb_precision': float(pp_v),
        'mean_sops': float(dict_opt.get('mean_sops', 0.0)),
        'mean_sparsity': float(dict_opt.get('mean_sparsity', 0.0)),
        'avg_timesteps': float(t_opt),
        'hyperparameters': {
            'T_max': int(model.T_max),
            'early_exit_t': int(model.early_exit_t),
            'beta': float(model.beta),
            'in_channels': 1,
            'num_classes': 4
        }
    }
    torch.save(checkpoint_data, pth_path)
    torch.save(model.state_dict(), pt_path)
    print(f"\n[✔] Saved optimized model checkpoint to: '{pth_path}' and '{pt_path}'", flush=True)

    # 10. Export Updated INT8 Po2 Weights to Vivado Hex ROMs
    hex_destinations = [
        os.path.join("rtl", "model_classical_ssan_weights.hex"),
        "model_classical_ssan_weights.hex",
        os.path.join("vivado", "model_classical_ssan_weights.hex")
    ]
    export_weights_to_verilog_hex(model, hex_destinations)

    # 11. Save Optimized Benchmark Results to JSON and CSV
    os.makedirs("results", exist_ok=True)
    summary_out = {
        'optimization_strategy': 'Feature-Space SMOTE (RR features) + Temporal Shift Jitter (waveforms) + Class-Balanced Focal Loss',
        'overall_accuracy': float(acc_opt),
        'macro_f1': float(f1_opt),
        'veb_sensitivity': float(se_v),
        'veb_precision': float(pp_v),
        'avg_timesteps': float(t_opt),
        'mean_sops': float(dict_opt.get('mean_sops', 0.0)),
        'mean_sparsity': float(dict_opt.get('mean_sparsity', 0.0)),
        'per_class': dict_opt['per_class'],
        'noise_stress_testing_nstdb': nstdb_results
    }
    with open(os.path.join("results", "optimized_best_options_summary.json"), "w") as f:
        json.dump(summary_out, f, indent=2)
    print(f"[✔] Exported optimized summary report to: 'results/optimized_best_options_summary.json'", flush=True)

    total_time = time.time() - start_time
    print(f"\n[+] Total Optimization Run Time: {total_time:.2f} seconds ({total_time/60.0:.1f} minutes).", flush=True)
    print("="*84 + "\n", flush=True)

if __name__ == "__main__":
    run_optimized_benchmark()
