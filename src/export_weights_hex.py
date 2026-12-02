# ==============================================================================
# PYTHON WEIGHT EXPORTER: INT8 POWER-OF-TWO (Po2) TO HEX C++ HEADER CONVERTER
# Converts PyTorch INT8 quantized weights into two's complement Hexadecimal (0xXX)
# ==============================================================================

import numpy as np

def int8_to_hex(val):
    """Converts a signed int8 integer (-128 to 127) to 2's complement 8-bit hex string."""
    val = int(val)
    if val < 0:
        val = (1 << 8) + val  # Two's complement representation
    return f"0x{val:02X}"

def export_matrix_to_hex_header(weight_dict, output_header_path="weights_and_params.h"):
    """
    Exports dictionary of numpy int8 weight matrices into synthesizable C++ Hex header format.
    """
    with open(output_header_path, "w") as f:
        f.write("// ==============================================================================\n")
        f.write("// HEXADECIMAL INT8 POWER-OF-TWO (Po2) WEIGHTS & NEUROMORPHIC PARAMS\n")
        f.write("// Target: AMD-Xilinx PYNQ-Z2 (Zynq-7020 FPGA - Vitis HLS Synthesizable)\n")
        f.write("// ==============================================================================\n\n")
        f.write("#ifndef WEIGHTS_AND_PARAMS_H\n")
        f.write("#define WEIGHTS_AND_PARAMS_H\n\n")
        f.write("#include <stdint.h>\n")
        f.write("#include <ap_int.h>\n\n")
        f.write("// LIF Neuron Hyperparameters\n")
        f.write("const int16_t THRESHOLD_C1 = 0x0010; // Threshold = 1.0 (Q4.4)\n")
        f.write("const int16_t THRESHOLD_C2 = 0x0010;\n")
        f.write("const int16_t THRESHOLD_S1 = 0x0010;\n")
        f.write("const int16_t BETA_FP      = 0x00E6; // Decay beta = 0.9 (230/256)\n\n")

        for name, matrix in weight_dict.items():
            shape = matrix.shape
            print(f"[*] Exporting '{name}' with shape {shape} in Hexadecimal format...")
            
            if len(shape) == 2:
                rows, cols = shape
                f.write(f"// Layer '{name}' ({rows}x{cols} INT8 Hex Matrix)\n")
                f.write(f"const int8_t {name}[{rows}][{cols}] = {{\n")
                for r in range(rows):
                    f.write("    { ")
                    hex_vals = [int8_to_hex(matrix[r, c]) for c in range(cols)]
                    f.write(", ".join(hex_vals))
                    f.write(" }" + ("," if r < rows - 1 else "") + "\n")
                f.write("};\n\n")
                
            elif len(shape) == 3:
                out_ch, in_ch, k_len = shape
                f.write(f"// Conv Layer '{name}' ({out_ch}x{in_ch}x{k_len} INT8 Hex Tensor)\n")
                f.write(f"const int8_t {name}[{out_ch}][{in_ch}][{k_len}] = {{\n")
                for o in range(out_ch):
                    f.write("    {\n")
                    for i in range(in_ch):
                        f.write("        { ")
                        hex_vals = [int8_to_hex(matrix[o, i, k]) for k in range(k_len)]
                        f.write(", ".join(hex_vals))
                        f.write(" }" + ("," if i < in_ch - 1 else "") + "\n")
                    f.write("    }" + ("," if o < out_ch - 1 else "") + "\n")
                f.write("};\n\n")

        f.write("#endif // WEIGHTS_AND_PARAMS_H\n")
    print(f"[+] Hexadecimal C++ header exported successfully to '{output_header_path}'!")

if __name__ == "__main__":
    # Example Po2 INT8 weight tensors
    w_conv1 = np.array([
        [ 2,  4,  2], [-2,  4, -2], [ 4,  8,  4], [-4,  2, -4],
        [ 2, -4,  2], [ 8,  4,  8], [-2, -4, -2], [ 4, -8,  4],
        [ 2,  2,  4], [-4,  4, -2], [ 2,  8,  2], [-8,  2, -4],
        [ 4, -2,  4], [ 2,  4,  8], [-4, -2, -4], [ 8, -4,  8]
    ], dtype=np.int8)

    w_conv2 = np.random.choice([2, -2, 4, -4], size=(24, 16, 3)).astype(np.int8)
    w_stage1 = np.random.choice([2, -2, 4, -4, 8, -8], size=(2, 486)).astype(np.int8)
    w_stage2_l1 = np.random.choice([2, -2, 4, -4], size=(128, 486)).astype(np.int8)
    w_stage2_l2 = np.random.choice([2, -2, 4, -4], size=(4, 128)).astype(np.int8)
    
    weights = {
        "W_conv1": w_conv1,
        "W_conv2": w_conv2,
        "W_stage1": w_stage1,
        "W_stage2_l1": w_stage2_l1,
        "W_stage2_l2": w_stage2_l2
    }
    
    export_matrix_to_hex_header(weights, "weights_and_params.h")
