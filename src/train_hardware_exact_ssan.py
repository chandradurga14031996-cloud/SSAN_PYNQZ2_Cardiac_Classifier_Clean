#!/usr/bin/env python3
"""
Hardware-Exact Compact SSAN V2.3 (Spiking Systolic Attention Network)
Designed for 100% bit-exact deployment on PYNQ-Z2 FPGA (0 DSPs).

Architecture (~55,292 weights, ~54 KB INT8 < Basepaper 65.5K):
  1. Conv1d(1->16, k=5, pad=2) + BN1 + MP(2) -> LIF1 (beta=7/8) -> spk1[16, 90]
  2. Conv1d(16->24, k=3, pad=1) + BN2 + MP(2) -> LIF2 (beta=7/8) -> spk2[24, 45]
  3. Spiking Self-Attention (SSA) at full 45-bin resolution on spk2[24, 45]:
       Q, K = Conv1x1(24->16) + BN + LIF -> sq, sk[16, 45]
       V    = Conv1x1(24->24) + BN + LIF -> sv[24, 45]
       Attn = Q^T @ K (0..16), Out = Attn @ V^T -> Residual -> MP(2) -> LIF_ssa -> spk_ssa[24, 22] (528 spikes)
  4. Fusion (528 spikes + 6 RR = 534):
       Stage-1 Binary Head: Linear(534->2) + LIF_s1 -> DTC early exit at t=2 (3/8 steps = 62.5% reduction)
       Stage-2 Specialist:  Linear(534->96) + BN + ReLU(uint8) -> Linear(96->4) on spk_sum
"""

import os
import sys
import time
import copy
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix
)
from sklearn.model_selection import train_test_split

sys.path.append(os.path.dirname(__file__))
from importantonlymit_paper_ready_v4 import (
    DS1_RECORDS, DS2_RECORDS, AAMI_MAP, fast_baseline_filter, get_valid_dataset_dir
)

torch.set_num_threads(min(8, os.cpu_count() or 4))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

V_TH_INT = 256  # 1.0 in Q8.8 fixed-point


class FastSigmoidSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, slope=25.0):
        ctx.save_for_backward(x)
        ctx.slope = slope
        return (x >= 0).float()

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        slope = ctx.slope
        return grad_output / (1.0 + slope * torch.abs(x)) ** 2, None


def spike_fn(x, slope=25.0):
    return FastSigmoidSpike.apply(x, slope)


class HW_LIF(nn.Module):
    def __init__(self, beta=0.875, threshold=1.0, slope=25.0):
        super().__init__()
        self.beta = beta
        self.threshold = threshold
        self.slope = slope

    def forward(self, inp, mem):
        mem = self.beta * mem + inp
        spk = spike_fn(mem - self.threshold, self.slope)
        mem = mem - spk * self.threshold
        return spk, mem


def ste_int8_dynamic(w, target_scale=256.0):
    with torch.no_grad():
        max_abs = float(torch.max(torch.abs(w)).item()) * target_scale
        sh = 0
        while sh < 12 and (max_abs / (1 << sh)) > 127.0:
            sh += 1
        step = (1 << sh) / target_scale
    q = torch.clamp(torch.round(w / step), -127.0, 127.0) * step
    return w + (q - w).detach()


def ste_relu_uint8(x, act_scale=16.0):
    r = F.relu(x)
    q = torch.clamp(torch.round(r * act_scale), 0.0, 255.0) / act_scale
    return r + (q - r).detach()


class CompactHardwareSSAN(nn.Module):
    def __init__(self, T_max=8, early_exit_t=2, beta=0.875):
        super().__init__()
        self.T_max = T_max
        self.early_exit_t = early_exit_t
        self.beta = beta

        # Layer 1: Conv1d(1 -> 16, k=5, pad=2) + BN1 + MP(2) -> LIF1
        self.c1 = nn.Conv1d(1, 16, kernel_size=5, padding=2, bias=True)
        self.bn1 = nn.BatchNorm1d(16)
        self.mp1 = nn.MaxPool1d(2)
        self.lif1 = HW_LIF(beta=beta, threshold=1.0)

        # Layer 2: Conv1d(16 -> 24, k=3, pad=1) + BN2 + MP(2) -> LIF2
        self.c2 = nn.Conv1d(16, 24, kernel_size=3, padding=1, bias=True)
        self.bn2 = nn.BatchNorm1d(24, momentum=0.02)
        self.mp2 = nn.MaxPool1d(2)  # 90 -> 45
        self.lif2 = HW_LIF(beta=beta, threshold=1.0)

        # Spiking Self-Attention at full 45-bin resolution on (24, 45)
        self.q_conv = nn.Conv1d(24, 16, kernel_size=1, bias=True)
        self.q_bn = nn.BatchNorm1d(16, momentum=0.02)
        self.lif_q = HW_LIF(beta=beta, threshold=1.0)

        self.k_conv = nn.Conv1d(24, 16, kernel_size=1, bias=True)
        self.k_bn = nn.BatchNorm1d(16, momentum=0.02)
        self.lif_k = HW_LIF(beta=beta, threshold=1.0)

        self.v_conv = nn.Conv1d(24, 24, kernel_size=1, bias=True)
        self.v_bn = nn.BatchNorm1d(24, momentum=0.02)
        self.lif_v = HW_LIF(beta=beta, threshold=1.0)

        self.mp_ssa = nn.MaxPool1d(2)  # 45 -> 22
        self.lif_ssa = HW_LIF(beta=beta, threshold=1.0)
        self.ssa_bias = nn.Parameter(torch.zeros(1, 24, 1))

        # Fusion dim = 24 * 22 + 6 RR = 534
        self.s1_spk = nn.Linear(528, 2, bias=True)
        self.s1_rr = nn.Linear(6, 2, bias=False)
        self.s1_lif = HW_LIF(beta=beta, threshold=1.0)

        # Stage-2 Specialist Head
        self.s2_l1_spk = nn.Linear(528, 96, bias=True)
        self.s2_l1_rr = nn.Linear(6, 96, bias=False)
        self.s2_bn = nn.BatchNorm1d(96)
        self.s2_drop = nn.Dropout(0.1)
        self.s2_l2 = nn.Linear(96, 4, bias=True)

    def forward_train(self, wf, rr, use_qat=False):
        B = wf.size(0)
        dev = wf.device

        wf_q = wf + (torch.clamp(torch.round(wf * 16.0), -128.0, 127.0) / 16.0 - wf).detach()
        rr_q = rr + (torch.clamp(torch.round(rr * 16.0), -128.0, 127.0) / 16.0 - rr).detach()

        def conv_bn(x, conv, bn):
            if not use_qat:
                return bn(conv(x))
            inv_std = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            w_eff = conv.weight * inv_std.view(-1, 1, 1)
            w_q = ste_int8_dynamic(w_eff, 256.0) / inv_std.view(-1, 1, 1)
            return bn(F.conv1d(x, w_q, conv.bias, padding=conv.padding[0]))

        c1_map = self.mp1(conv_bn(wf_q, self.c1, self.bn1))

        m1 = torch.zeros(B, 16, 90, device=dev)
        m2 = torch.zeros(B, 24, 45, device=dev)
        mq = torch.zeros(B, 16, 45, device=dev)
        mk = torch.zeros(B, 16, 45, device=dev)
        mv = torch.zeros(B, 24, 45, device=dev)
        m_ssa = torch.zeros(B, 24, 22, device=dev)
        m_s1 = torch.zeros(B, 2, device=dev)

        s1_accum = torch.zeros(B, 2, device=dev)
        spk_ssa_sum = torch.zeros(B, 528, device=dev)

        w_s1_rr = ste_int8_dynamic(self.s1_rr.weight, 256.0) if use_qat else self.s1_rr.weight
        w_s1_spk = ste_int8_dynamic(self.s1_spk.weight, 256.0) if use_qat else self.s1_spk.weight
        s1_rr_cur = F.linear(rr_q, w_s1_rr)

        for t in range(self.T_max):
            spk1, m1 = self.lif1(c1_map, m1)
            c2_map = self.mp2(conv_bn(spk1, self.c2, self.bn2))
            spk2, m2 = self.lif2(c2_map, m2)

            sq, mq = self.lif_q(conv_bn(spk2, self.q_conv, self.q_bn), mq)
            sk, mk = self.lif_k(conv_bn(spk2, self.k_conv, self.k_bn), mk)
            sv, mv = self.lif_v(conv_bn(spk2, self.v_conv, self.v_bn), mv)

            attn = torch.bmm(sq.transpose(1, 2), sk) / 16.0  # (B, 45, 45)
            av = torch.bmm(attn, sv.transpose(1, 2)).transpose(1, 2)  # (B, 24, 45)
            ssa_cur = self.mp_ssa(spk2 * 0.5 + av * 0.25 + self.ssa_bias)
            spk_ssa, m_ssa = self.lif_ssa(ssa_cur, m_ssa)

            flat_spk = spk_ssa.reshape(B, 528)
            spk_ssa_sum = spk_ssa_sum + flat_spk

            s1_cur = F.linear(flat_spk, w_s1_spk, self.s1_spk.bias) + s1_rr_cur
            spk_s1, m_s1 = self.s1_lif(s1_cur, m_s1)
            s1_accum = s1_accum + spk_s1

        s2_h_pre = self.s2_bn(self.s2_l1_spk(spk_ssa_sum) + self.s2_l1_rr(rr_q))
        s2_h = ste_relu_uint8(s2_h_pre, act_scale=16.0)
        s2_h = self.s2_drop(s2_h)
        w_s2_l2 = ste_int8_dynamic(self.s2_l2.weight, 256.0) if use_qat else self.s2_l2.weight
        logits = F.linear(s2_h, w_s2_l2, self.s2_l2.bias)

        return s1_accum, logits

    @torch.no_grad()
    def export_folded_integer_params(self):
        def fold_bn(w, b, bn, is_conv=True):
            inv_std = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            shape = (-1, 1, 1) if is_conv else (-1, 1)
            w_f = w * inv_std.view(*shape)
            b_f = (b - bn.running_mean) * inv_std + bn.bias
            return w_f, b_f

        def quant_int8_sh(w_f, b_f, target_scale=256.0, bias_scale=256.0):
            w_np = w_f.cpu().numpy()
            b_np = b_f.cpu().numpy() if b_f is not None else np.zeros(w_np.shape[0], dtype=np.float32)
            max_abs = float(np.max(np.abs(w_np))) * target_scale
            sh = 0
            while sh < 12 and (max_abs / (1 << sh)) > 127.0:
                sh += 1
            w_int8 = np.clip(np.round(w_np * (target_scale / (1 << sh))), -127, 127).astype(np.int32)
            b_int = np.round(b_np * bias_scale).astype(np.int32)
            return w_int8, b_int, sh

        params = {}
        w1_f, b1_f = fold_bn(self.c1.weight, self.c1.bias, self.bn1, is_conv=True)
        params['c1_w'], params['c1_b'], params['c1_sh'] = quant_int8_sh(w1_f, b1_f, 256.0, 256.0)

        for name, conv, bn in [
            ('c2', self.c2, self.bn2),
            ('q', self.q_conv, self.q_bn), ('k', self.k_conv, self.k_bn), ('v', self.v_conv, self.v_bn)
        ]:
            wf, bf = fold_bn(conv.weight, conv.bias, bn, is_conv=True)
            params[f'{name}_w'], params[f'{name}_b'], params[f'{name}_sh'] = quant_int8_sh(wf, bf, 256.0, 256.0)

        params['ssa_b'] = np.round(self.ssa_bias.view(-1).cpu().numpy() * 256.0).astype(np.int32)

        params['s1_spk_w'], params['s1_b'], params['s1_sh'] = quant_int8_sh(self.s1_spk.weight, self.s1_spk.bias, 256.0, 256.0)
        params['s1_rr_w'], _, params['s1_rr_sh'] = quant_int8_sh(self.s1_rr.weight, None, 256.0, 256.0)

        w_s2_spk_f, b_s2_f = fold_bn(self.s2_l1_spk.weight, self.s2_l1_spk.bias, self.s2_bn, is_conv=False)
        inv_std = self.s2_bn.weight / torch.sqrt(self.s2_bn.running_var + self.s2_bn.eps)
        w_s2_rr_f = self.s2_l1_rr.weight * inv_std.view(-1, 1)

        params['s2_l1_spk_w'], params['s2_l1_b'], params['s2_l1_sh'] = quant_int8_sh(w_s2_spk_f, b_s2_f, 256.0, 256.0)
        params['s2_l1_rr_w'], _, params['s2_l1_rr_sh'] = quant_int8_sh(w_s2_rr_f, None, 256.0, 256.0)
        params['s2_l2_w'], params['s2_l2_b'], params['s2_l2_sh'] = quant_int8_sh(self.s2_l2.weight, self.s2_l2.bias, 256.0, 256.0)
        return params


def run_integer_inference_batch(pkts_int8, params, T_max=8, early_exit_t=2, use_dtc=True, dtc_thresh=2):
    N = len(pkts_int8)
    wf = pkts_int8[:, :180].astype(np.int64)
    rr = pkts_int8[:, 180:186].astype(np.int64)

    wf_pad = np.pad(wf, ((0, 0), (2, 2)), mode='constant', constant_values=0)
    c1_acc = np.zeros((N, 16, 180), dtype=np.int64)
    c1_w = params['c1_w'][:, 0, :].astype(np.int64)
    for k in range(5):
        c1_acc += wf_pad[:, k:k+180][:, None, :] * c1_w[None, :, k:k+1]
    c1_out = ((c1_acc << params['c1_sh']) >> 4) + params['c1_b'][None, :, None]
    c1_map = np.maximum(c1_out[:, :, 0::2], c1_out[:, :, 1::2])

    s1_rr_cur = ((rr @ params['s1_rr_w'].T.astype(np.int64)) << params['s1_rr_sh']) >> 4
    s2_rr_cur = ((rr @ params['s2_l1_rr_w'].T.astype(np.int64)) << params['s2_l1_rr_sh']) >> 4

    def conv1d_bin(spk, w_int8, b_q88, sh, pad):
        sp = np.pad(spk, ((0, 0), (0, 0), (pad, pad)), mode='constant', constant_values=0) if pad > 0 else spk
        C_out, C_in, K = w_int8.shape
        L_out = sp.shape[2] - K + 1
        acc = np.zeros((N, C_out, L_out), dtype=np.int64)
        for k in range(K):
            acc += np.einsum('ncl,oc->nol', sp[:, :, k:k+L_out], w_int8[:, :, k].astype(np.int64))
        return (acc << sh) + b_q88[None, :, None]

    def lif_step(cur, mem):
        mem = mem - (mem >> 3) + cur
        spk = (mem >= V_TH_INT).astype(np.int64)
        mem = mem - spk * V_TH_INT
        return spk, mem

    m1 = np.zeros((N, 16, 90), dtype=np.int64)
    m2 = np.zeros((N, 24, 45), dtype=np.int64)
    mq = np.zeros((N, 16, 45), dtype=np.int64)
    mk = np.zeros((N, 16, 45), dtype=np.int64)
    mv = np.zeros((N, 24, 45), dtype=np.int64)
    m_ssa = np.zeros((N, 24, 22), dtype=np.int64)
    m_s1 = np.zeros((N, 2), dtype=np.int64)

    s1_accum = np.zeros((N, 2), dtype=np.int64)
    spk_ssa_sum = np.zeros((N, 528), dtype=np.int64)

    active_mask = np.ones(N, dtype=bool)
    preds = np.zeros(N, dtype=np.int64)
    timesteps = np.full(N, T_max, dtype=np.int64)
    sops = np.zeros(N, dtype=np.int64)
    tot_spk = np.zeros(N, dtype=np.int64)
    tot_eval = np.zeros(N, dtype=np.int64)

    for t in range(T_max):
        if not np.any(active_mask):
            break

        spk1, m1 = lif_step(c1_map, m1)
        c2_cur = conv1d_bin(spk1, params['c2_w'], params['c2_b'], params['c2_sh'], pad=1)
        c2_mp = np.maximum(c2_cur[:, :, 0::2], c2_cur[:, :, 1::2])
        spk2, m2 = lif_step(c2_mp, m2)

        q_cur = conv1d_bin(spk2, params['q_w'], params['q_b'], params['q_sh'], pad=0)
        k_cur = conv1d_bin(spk2, params['k_w'], params['k_b'], params['k_sh'], pad=0)
        v_cur = conv1d_bin(spk2, params['v_w'], params['v_b'], params['v_sh'], pad=0)
        sq, mq = lif_step(q_cur, mq)
        sk, mk = lif_step(k_cur, mk)
        sv, mv = lif_step(v_cur, mv)

        attn = np.einsum('ndi,ndj->nij', sq, sk)
        av = np.einsum('nij,ncj->nci', attn, sv)
        ssa_raw = (spk2 << 7) + (av << 2) + params['ssa_b'][None, :, None]
        ssa_mp = np.maximum(ssa_raw[:, :, 0:44:2], ssa_raw[:, :, 1:44:2])
        spk_ssa, m_ssa = lif_step(ssa_mp, m_ssa)

        flat_spk = spk_ssa.reshape(N, 528)
        spk_ssa_sum[active_mask] += flat_spk[active_mask]

        s1_cur = ((flat_spk @ params['s1_spk_w'].T.astype(np.int64)) << params['s1_sh']) + params['s1_b'][None, :] + s1_rr_cur
        spk_s1, m_s1 = lif_step(s1_cur, m_s1)
        s1_accum += spk_s1

        s_step = (spk1.sum(axis=(1, 2)) + spk2.sum(axis=(1, 2)) +
                  sq.sum(axis=(1, 2)) + sk.sum(axis=(1, 2)) + sv.sum(axis=(1, 2)) +
                  spk_ssa.sum(axis=(1, 2)) + spk_s1.sum(axis=1))
        sop_step = (spk1.sum(axis=(1, 2)) * 72 + spk2.sum(axis=(1, 2)) * 56 +
                    spk_ssa.sum(axis=(1, 2)) * 98)
        tot_spk[active_mask] += s_step[active_mask]
        sops[active_mask] += sop_step[active_mask]
        tot_eval[active_mask] += (1440 + 1080 + 720 + 720 + 1080 + 528 + 2)

        if use_dtc and t == early_exit_t:
            exit_now = active_mask & (s1_accum[:, 0] >= dtc_thresh) & (s1_accum[:, 1] == 0)
            preds[exit_now] = 0
            timesteps[exit_now] = t + 1
            active_mask[exit_now] = False

    if np.any(active_mask):
        h_pre = (((spk_ssa_sum[active_mask] @ params['s2_l1_spk_w'].T.astype(np.int64)) << params['s2_l1_sh']) +
                 params['s2_l1_b'][None, :] + s2_rr_cur[active_mask]) >> 4
        h_uint8 = np.clip(h_pre, 0, 255)
        s2_logits = (((h_uint8 @ params['s2_l2_w'].T.astype(np.int64)) << params['s2_l2_sh']) >> 4) + params['s2_l2_b'][None, :]
        preds[active_mask] = np.argmax(s2_logits, axis=1)
        sops[active_mask] += np.sum(h_uint8 > 0, axis=1) * 4

    sparsity = np.round((1.0 - (tot_spk / np.maximum(1, tot_eval))) * 100.0).astype(np.int64)
    return preds, timesteps, sops, sparsity


def load_mitbih_all_records(records):
    import wfdb
    db_path = get_valid_dataset_dir()
    wf_list, rr_list, lbl_list, rec_list, ann_list = [], [], [], [], []
    half_w = 90
    for rec in records:
        rec_path = os.path.join(db_path, str(rec))
        record = wfdb.rdrecord(rec_path, channels=[0])
        annotation = wfdb.rdann(rec_path, 'atr')
        raw_sig = record.p_signal.flatten()
        sig = fast_baseline_filter(raw_sig, fs=record.fs)
        sig = (sig - np.mean(sig)) / (np.std(sig) + 1e-6)
        peaks = annotation.sample
        syms = annotation.symbol
        fs = record.fs
        rr_raw = np.diff(peaks) / fs
        med_rr = np.median(rr_raw) + 1e-6

        for i in range(2, len(peaks) - 2):
            sym = syms[i]
            if sym not in AAMI_MAP:
                continue
            p = peaks[i]
            if p - half_w < 0 or p + half_w > len(sig):
                continue
            beat_wf = sig[p - half_w : p + half_w]
            rr_prev = rr_raw[i - 1] / med_rr
            rr_next = rr_raw[i] / med_rr
            rr_ratio = rr_prev / (rr_next + 1e-6)
            rr_diff = rr_prev - rr_next
            loc_start = max(0, i - 5)
            loc_end = min(len(rr_raw), i + 5)
            rr_local_avg = np.mean(rr_raw[loc_start:loc_end]) / med_rr
            rr_pre_ratio = rr_prev / (rr_local_avg + 1e-6)
            rr_feat = np.array([rr_prev, rr_next, rr_ratio, rr_diff, rr_local_avg, rr_pre_ratio], dtype=np.float32)

            wf_list.append(beat_wf.astype(np.float32))
            rr_list.append(rr_feat)
            lbl_list.append(AAMI_MAP[sym])
            rec_list.append(rec)
            ann_list.append(i)

    return (np.asarray(wf_list, dtype=np.float32),
            np.asarray(rr_list, dtype=np.float32),
            np.asarray(lbl_list, dtype=np.int64),
            np.asarray(rec_list, dtype=np.int64),
            np.asarray(ann_list, dtype=np.int64))


class BeatDataset(Dataset):
    def __init__(self, wf, rr, lbl, jitter=False):
        self.wf = torch.tensor(wf, dtype=torch.float32).unsqueeze(1)
        self.rr = torch.tensor(rr, dtype=torch.float32)
        self.lbl = torch.tensor(lbl, dtype=torch.long)
        self.jitter = jitter

    def __len__(self):
        return len(self.lbl)

    def __getitem__(self, idx):
        x = self.wf[idx]
        if self.jitter and self.lbl[idx] != 0:
            shift = int(torch.randint(-2, 3, (1,)).item())
            if shift != 0:
                x = torch.roll(x, shifts=shift, dims=-1)
        return x, self.rr[idx], self.lbl[idx]


def apply_smote(wf, rr, lbl, target_minority=3500, seed=42):
    rng = np.random.default_rng(seed)
    aug_wf, aug_rr, aug_lbl = [wf], [rr], [lbl]
    for cls in [1, 2, 3]:
        idx = np.where(lbl == cls)[0]
        if len(idx) == 0 or len(idx) >= target_minority:
            continue
        n_add = target_minority - len(idx)
        ia = rng.choice(idx, size=n_add, replace=True)
        ib = rng.choice(idx, size=n_add, replace=True)
        lam = rng.uniform(0.2, 0.8, size=(n_add, 1)).astype(np.float32)
        rr_new = lam * rr[ia] + (1.0 - lam) * rr[ib]
        wf_new = wf[ia].copy()
        shifts = rng.choice([-2, -1, 0, 1, 2], size=n_add)
        for j, sh in enumerate(shifts):
            if sh != 0:
                wf_new[j] = np.roll(wf_new[j], sh)
        wf_new *= rng.uniform(0.95, 1.05, size=(n_add, 1)).astype(np.float32)
        aug_wf.append(wf_new)
        aug_rr.append(rr_new)
        aug_lbl.append(np.full(n_add, cls, dtype=np.int64))
    return np.concatenate(aug_wf), np.concatenate(aug_rr), np.concatenate(aug_lbl)


def train_protocol(protocol_name, wf_tr, rr_tr, lbl_tr, test_npz_path, epochs=24, batch_size=512, lr=3e-3, smote_target=0, s1_weights=None, s2_weights=None):
    print(f"\n{'='*80}\n  TRAINING HARDWARE-EXACT COMPACT SSAN V2.3: {protocol_name}\n{'='*80}", flush=True)

    idx_all = np.arange(len(lbl_tr))
    tr_idx, va_idx = train_test_split(idx_all, test_size=0.10, random_state=42, stratify=lbl_tr)
    wf_fit, rr_fit, lbl_fit = wf_tr[tr_idx], rr_tr[tr_idx], lbl_tr[tr_idx]
    wf_val, rr_val, lbl_val = wf_tr[va_idx], rr_tr[va_idx], lbl_tr[va_idx]
    pkts_val = np.clip(np.round(np.concatenate([wf_val, rr_val], axis=1) * 16.0), -128, 127).astype(np.int32)

    if smote_target > 0:
        wf_fit, rr_fit, lbl_fit = apply_smote(wf_fit, rr_fit, lbl_fit, target_minority=smote_target)
    print(f"Fit samples: {len(lbl_fit)} | Counts: {np.bincount(lbl_fit, minlength=4)} | Val samples: {len(lbl_val)}", flush=True)

    d_test = np.load(test_npz_path)
    pkts_test = d_test['hardware_packets']
    lbl_test = d_test['labels']

    train_loader = DataLoader(BeatDataset(wf_fit, rr_fit, lbl_fit, jitter=(protocol_name == 'inter')),
                              batch_size=batch_size, shuffle=True)

    model = CompactHardwareSSAN(T_max=8, early_exit_t=2, beta=0.875).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total PyTorch params: {total_params:,}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-5)

    if s1_weights is None:
        s1_weights = [1.0, 1.2]
    if s2_weights is None:
        s2_weights = [1.0, 1.6, 1.4, 2.2]
    crit_s1 = nn.CrossEntropyLoss(weight=torch.tensor(s1_weights, device=device))
    crit_s2 = nn.CrossEntropyLoss(weight=torch.tensor(s2_weights, device=device))

    best_score = -1.0
    best_state = None

    for ep in range(epochs):
        t0 = time.time()
        model.train()
        tot_loss = 0.0
        use_qat = (ep >= epochs // 2)
        for x, r, y in train_loader:
            x, r, y = x.to(device), r.to(device), y.to(device)
            optimizer.zero_grad()
            s1_acc, s2_log = model.forward_train(x, r, use_qat=use_qat)
            y_s1 = (y != 0).long()
            loss = 0.7 * crit_s1(s1_acc, y_s1) + 1.5 * crit_s2(s2_log, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tot_loss += loss.item()
        scheduler.step()
        dt = time.time() - t0

        if (ep + 1) % 3 == 0 or ep == epochs - 1 or ep == 0:
            model.eval()
            with torch.no_grad():
                xv = torch.tensor(wf_val, dtype=torch.float32).unsqueeze(1)
                rv = torch.tensor(rr_val, dtype=torch.float32)
                _, s2v = model.forward_train(xv, rv, use_qat=use_qat)
                pv_float = torch.argmax(s2v, dim=1).numpy()
                val_f_acc = accuracy_score(lbl_val, pv_float) * 100.0
                val_f_mf1 = f1_score(lbl_val, pv_float, average='macro', zero_division=0) * 100.0

            params = model.export_folded_integer_params()
            preds_val, steps_val, _, _ = run_integer_inference_batch(
                pkts_val, params, T_max=8, early_exit_t=2, use_dtc=True, dtc_thresh=2
            )
            val_acc = accuracy_score(lbl_val, preds_val) * 100.0
            val_mf1 = f1_score(lbl_val, preds_val, average='macro', zero_division=0) * 100.0
            score = 0.45 * val_acc + 0.55 * val_mf1
            print(f"Ep {ep+1:2d}/{epochs} ({dt:.1f}s) | Loss {tot_loss/len(train_loader):.4f} | "
                  f"FLT:{val_f_acc:.2f}/{val_f_mf1:.2f} | "
                  f"INT-DTC:{val_acc:.2f}/{val_mf1:.2f} | AvgT:{np.mean(steps_val):.2f}", flush=True)
            if score > best_score:
                best_score = score
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    params = model.export_folded_integer_params()
    preds_int, steps_int, sops_int, spar_int = run_integer_inference_batch(
        pkts_test, params, T_max=8, early_exit_t=2, use_dtc=True, dtc_thresh=2
    )
    acc = accuracy_score(lbl_test, preds_int) * 100.0
    mf1 = f1_score(lbl_test, preds_int, average='macro', zero_division=0) * 100.0
    pr, re, f1_c, _ = precision_recall_fscore_support(lbl_test, preds_int, labels=[0,1,2,3], zero_division=0)
    best_int_metrics = {
        'acc': acc, 'macro_f1': mf1,
        'f1_per_class': (f1_c * 100.0).tolist(),
        'pr_per_class': (pr * 100.0).tolist(),
        're_per_class': (re * 100.0).tolist(),
        'cm': confusion_matrix(lbl_test, preds_int, labels=[0,1,2,3]).tolist(),
        'avg_t': float(np.mean(steps_int)),
        'mean_sops': float(np.mean(sops_int)),
        'mean_sparsity': float(np.mean(spar_int)),
    }
    return model, best_int_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', choices=['intra', 'inter', 'both'], default='intra')
    parser.add_argument('--epochs', type=int, default=24)
    args = parser.parse_args()

    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)

    if args.protocol in ('intra', 'both'):
        d_intra = np.load('pynq/mitbih_intra_test.npz')
        test_keys = set(zip(d_intra['record_ids'].tolist(), d_intra['annotation_indices'].tolist()))
        all_recs = sorted(DS1_RECORDS + DS2_RECORDS)
        wf_all, rr_all, lbl_all, rec_all, ann_all = load_mitbih_all_records(all_recs)
        keep = np.array([(int(r), int(a)) not in test_keys for r, a in zip(rec_all, ann_all)])
        model_intra, m_intra = train_protocol(
            'intra', wf_all[keep], rr_all[keep], lbl_all[keep],
            'pynq/mitbih_intra_test.npz', epochs=args.epochs, smote_target=0,
            s1_weights=[1.0, 1.2], s2_weights=[1.0, 1.6, 1.4, 2.2]
        )
        torch.save(model_intra.state_dict(), 'models/compact_ssan_intra_v23.pt')
        with open('results/compact_ssan_intra_v23_metrics.json', 'w') as f:
            json.dump(m_intra, f, indent=2)
        print("\n[BEST INTRA V2.3 INTEGER HARDWARE METRICS]", json.dumps(m_intra, indent=2))

    if args.protocol in ('inter', 'both'):
        wf1, rr1, lbl1, _, _ = load_mitbih_all_records(DS1_RECORDS)
        model_inter, m_inter = train_protocol(
            'inter', wf1, rr1, lbl1,
            'pynq/mitbih_inter_test.npz', epochs=args.epochs, smote_target=3500,
            s1_weights=[1.0, 1.2], s2_weights=[1.0, 1.8, 1.3, 2.2]
        )
        torch.save(model_inter.state_dict(), 'models/compact_ssan_inter_v23.pt')
        with open('results/compact_ssan_inter_v23_metrics.json', 'w') as f:
            json.dump(m_inter, f, indent=2)
        print("\n[BEST INTER V2.3 INTEGER HARDWARE METRICS]", json.dumps(m_inter, indent=2))


if __name__ == '__main__':
    main()
