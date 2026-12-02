#!/usr/bin/env python3
"""
Exports a trained CompactHardwareSSAN V2.3 checkpoint into synthesizable Verilog artifacts:
  1. rtl/ssan_weights_64.hex  (8192 x 64-bit little-endian INT8 weight ROM for BRAM $readmemh)
  2. rtl/ssan_params.vh       (folded biases, Conv1/S1_RR weights, layer shifts)
  3. rtl/xsim_test_vectors.hex & rtl/xsim_expected.txt (for bit-exact xsim RTL verification)
"""

import os
import sys
import argparse
import numpy as np
import torch

sys.path.append(os.path.dirname(__file__))
from train_hardware_exact_ssan import CompactHardwareSSAN, run_integer_inference_batch

ADDR_C2_BASE     = 0     # 3 * 16 * 3 = 144 words
ADDR_Q_BASE      = 144   # 24 * 2     = 48 words
ADDR_K_BASE      = 192   # 24 * 2     = 48 words
ADDR_V_BASE      = 240   # 24 * 3     = 72 words
ADDR_S1_BASE     = 312   # 528        = 528 words
ADDR_S2_L1_BASE  = 840   # 12 * 528   = 6336 words
ADDR_S2_L2_BASE  = 7176  # 96         = 96 words
ADDR_S2_RR_BASE  = 7272  # 12 * 6     = 72 words
TOTAL_ROM_WORDS  = 8192


def pack_8_bytes(byte_vals):
    word = 0
    for idx in range(8):
        v = int(byte_vals[idx]) & 0xFF
        word |= (v << (8 * idx))
    return word


def export_rtl_artifacts(ckpt_path, out_dir="rtl", npz_path="pynq/mitbih_intra_test.npz", n_xsim=80, dtc_thresh=2):
    os.makedirs(out_dir, exist_ok=True)
    model = CompactHardwareSSAN(T_max=8, early_exit_t=2, beta=0.875)
    sd = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(sd)
    model.eval()

    params = model.export_folded_integer_params()
    rom_words = [0] * TOTAL_ROM_WORDS

    # 1. C2: (24, 16, 3) -> 3 groups of 8 co
    c2_w = params['c2_w']
    for k in range(3):
        for ci in range(16):
            for grp in range(3):
                rom_words[ADDR_C2_BASE + (k * 16 + ci) * 3 + grp] = pack_8_bytes(c2_w[grp*8:(grp+1)*8, ci, k])

    # 2. Q: (16, 24, 1) -> 2 groups of 8 co
    q_w = params['q_w'][:, :, 0]
    for ci in range(24):
        for grp in range(2):
            rom_words[ADDR_Q_BASE + ci * 2 + grp] = pack_8_bytes(q_w[grp*8:(grp+1)*8, ci])

    # 3. K: (16, 24, 1) -> 2 groups of 8 co
    k_w = params['k_w'][:, :, 0]
    for ci in range(24):
        for grp in range(2):
            rom_words[ADDR_K_BASE + ci * 2 + grp] = pack_8_bytes(k_w[grp*8:(grp+1)*8, ci])

    # 4. V: (24, 24, 1) -> 3 groups of 8 co
    v_w = params['v_w'][:, :, 0]
    for ci in range(24):
        for grp in range(3):
            rom_words[ADDR_V_BASE + ci * 3 + grp] = pack_8_bytes(v_w[grp*8:(grp+1)*8, ci])

    # 5. S1_spk: (2, 528)
    s1_w = params['s1_spk_w']
    for ci in range(528):
        rom_words[ADDR_S1_BASE + ci] = pack_8_bytes([s1_w[0, ci], s1_w[1, ci], 0, 0, 0, 0, 0, 0])

    # 6. S2_L1_spk: (96, 528)
    s2_l1_w = params['s2_l1_spk_w']
    for grp in range(12):
        for ci in range(528):
            rom_words[ADDR_S2_L1_BASE + grp * 528 + ci] = pack_8_bytes(s2_l1_w[grp*8:(grp+1)*8, ci])

    # 7. S2_L2: (4, 96)
    s2_l2_w = params['s2_l2_w']
    for ci in range(96):
        rom_words[ADDR_S2_L2_BASE + ci] = pack_8_bytes([s2_l2_w[0, ci], s2_l2_w[1, ci], s2_l2_w[2, ci], s2_l2_w[3, ci], 0, 0, 0, 0])

    # 8. S2_RR: (96, 6)
    s2_rr_w = params['s2_l1_rr_w']
    for grp in range(12):
        for j in range(6):
            rom_words[ADDR_S2_RR_BASE + grp * 6 + j] = pack_8_bytes(s2_rr_w[grp*8:(grp+1)*8, j])

    hex_path = os.path.join(out_dir, "ssan_weights_64.hex")
    with open(hex_path, "w") as f:
        for w in rom_words:
            f.write(f"{w:016X}\n")
    print(f"[+] Wrote {TOTAL_ROM_WORDS} x 64-bit ROM words to '{hex_path}'")

    vh_path = os.path.join(out_dir, "ssan_params.vh")
    with open(vh_path, "w") as f:
        f.write("// Auto-generated V2.3 hardware parameters for CompactHardwareSSAN\n")
        f.write(f"localparam [3:0] C1_SH       = 4'd{params['c1_sh']};\n")
        f.write(f"localparam [3:0] C2_SH       = 4'd{params['c2_sh']};\n")
        f.write(f"localparam [3:0] Q_SH        = 4'd{params['q_sh']};\n")
        f.write(f"localparam [3:0] K_SH        = 4'd{params['k_sh']};\n")
        f.write(f"localparam [3:0] V_SH        = 4'd{params['v_sh']};\n")
        f.write(f"localparam [3:0] S1_SH       = 4'd{params['s1_sh']};\n")
        f.write(f"localparam [3:0] S1_RR_SH    = 4'd{params['s1_rr_sh']};\n")
        f.write(f"localparam [3:0] S2_L1_SH    = 4'd{params['s2_l1_sh']};\n")
        f.write(f"localparam [3:0] S2_L1_RR_SH = 4'd{params['s2_l1_rr_sh']};\n")
        f.write(f"localparam [3:0] S2_L2_SH    = 4'd{params['s2_l2_sh']};\n")
        f.write(f"localparam [3:0] DTC_THRESH  = 4'd{dtc_thresh};\n\n")

        def write_int8_fn(fname, arr, idx_bits):
            f.write(f"function signed [7:0] {fname};\n")
            f.write(f"    input [{idx_bits-1}:0] idx;\n")
            f.write("    begin\n        case (idx)\n")
            for idx, val in enumerate(arr.flatten()):
                v = int(val)
                if v < 0:
                    f.write(f"            {idx_bits}'d{idx}: {fname} = -8'sd{abs(v)};\n")
                else:
                    f.write(f"            {idx_bits}'d{idx}: {fname} = 8'sd{v};\n")
            f.write(f"            default: {fname} = 8'sd0;\n")
            f.write("        endcase\n    end\nendfunction\n\n")

        write_int8_fn("get_c1_w", params['c1_w'][:, 0, :], 7)
        write_int8_fn("get_s1_rr_w", params['s1_rr_w'], 4)

        def write_bias_fn(fname, arr, idx_bits):
            f.write(f"function signed [23:0] {fname};\n")
            f.write(f"    input [{idx_bits-1}:0] idx;\n")
            f.write("    begin\n        case (idx)\n")
            for idx, val in enumerate(arr.flatten()):
                v = int(val)
                if v < 0:
                    f.write(f"            {idx_bits}'d{idx}: {fname} = -24'sd{abs(v)};\n")
                else:
                    f.write(f"            {idx_bits}'d{idx}: {fname} = 24'sd{v};\n")
            f.write(f"            default: {fname} = 24'sd0;\n")
            f.write("        endcase\n    end\nendfunction\n\n")

        write_bias_fn("get_b1", params['c1_b'], 4)
        write_bias_fn("get_c2_b", params['c2_b'], 5)
        write_bias_fn("get_q_b", params['q_b'], 4)
        write_bias_fn("get_k_b", params['k_b'], 4)
        write_bias_fn("get_v_b", params['v_b'], 5)
        write_bias_fn("get_ssa_b", params['ssa_b'], 5)
        write_bias_fn("get_s1_b", params['s1_b'], 1)
        write_bias_fn("get_s2_l1_b", params['s2_l1_b'], 7)
        write_bias_fn("get_s2_l2_b", params['s2_l2_b'], 2)

    print(f"[+] Wrote Verilog parameter include to '{vh_path}'")

    if os.path.exists(npz_path):
        d = np.load(npz_path)
        pkts = d['hardware_packets']
        lbls = d['labels']
        sel_idx = []
        for c in range(4):
            c_idx = np.where(lbls == c)[0][:max(1, n_xsim // 4)]
            sel_idx.extend(c_idx.tolist())
        sel_idx = sel_idx[:n_xsim]
        sub_pkts = pkts[sel_idx]
        preds, steps, sops, spar = run_integer_inference_batch(
            sub_pkts, params, T_max=8, early_exit_t=2, use_dtc=True, dtc_thresh=dtc_thresh
        )

        vec_path = os.path.join(out_dir, "xsim_test_vectors.hex")
        exp_path = os.path.join(out_dir, "xsim_expected.txt")
        with open(vec_path, "w") as fv, open(exp_path, "w") as fe:
            for row_i, pkt in enumerate(sub_pkts):
                for val in pkt:
                    fv.write(f"{int(val) & 0xFFFFFFFF:08X}\n")
                fe.write(f"{row_i} {int(preds[row_i])} {int(steps[row_i])} {int(sops[row_i])} {int(spar[row_i])}\n")
        print(f"[+] Wrote {len(sub_pkts)} balanced test beats to '{vec_path}' and '{exp_path}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="models/compact_ssan_intra_v23.pt")
    parser.add_argument("--npz", default="pynq/mitbih_intra_test.npz")
    parser.add_argument("--out", default="rtl")
    parser.add_argument("--n_xsim", type=int, default=80)
    parser.add_argument("--dtc_thresh", type=int, default=2)
    args = parser.parse_args()
    export_rtl_artifacts(args.ckpt, args.out, args.npz, args.n_xsim, args.dtc_thresh)
