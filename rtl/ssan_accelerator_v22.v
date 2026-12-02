// ==============================================================================
// VERILOG HDL HARDWARE ACCELERATOR V2.2: FULL-NETWORK COMPACT SSAN FOR PYNQ-Z2
// Target FPGA: AMD-Xilinx Zynq-7020 (PYNQ-Z2 PL Fabric @ 100 MHz)
//
// Features:
// 1. 0% DSP Slice Utilization ((* use_dsp = "no" *) LUT shift-add + binary-spike adds)
// 2. Full 1->16->16->16 Conv1D + Spiking Self-Attention(16, 22) + 6 RR Fusion
// 3. Hardware Dynamic Timestep Controller (DTC): Early Exit at t=2 (3/6 steps)
// 4. Bit-Plane Zero-Multiplier Stage-2 L1 (96 ReLU uint8) -> Stage-2 L2 (4 classes)
// 5. Bit-Exact Match with Python V2.2 Integer Simulator (V_TH=256, beta=7/8)
// ==============================================================================

`timescale 1ns / 1ps

(* use_dsp = "no" *)
module ssan_accelerator_top #(
    parameter WAVEFORM_LEN    = 180,
    parameter RR_FEAT_DIM     = 6,
    parameter INPUT_DIM       = 186,
    parameter NUM_TIMESTEPS   = 6,
    parameter EARLY_EXIT_T    = 2,
    parameter HEX_WEIGHT_FILE = "ssan_weights_64.hex"
)(
    input  wire        clk,
    input  wire        rst_n,

    // AXI4-Stream Slave Interface
    input  wire [31:0] s_axis_tdata,
    input  wire        s_axis_tvalid,
    output wire        s_axis_tready,
    input  wire        s_axis_tlast,

    // AXI4-Stream Master Interface
    output reg  [31:0] m_axis_tdata,
    output reg         m_axis_tvalid,
    input  wire        m_axis_tready,
    output reg         m_axis_tlast,

    // Real-Time Hardware Debug Probes
    output wire [31:0] probe_in_tdata,
    output wire        probe_in_tvalid,
    output wire        probe_in_tready,
    output wire        probe_in_tlast,
    output wire [31:0] probe_out_tdata,
    output wire        probe_out_tvalid,
    output wire        probe_out_tlast,
    output wire [2:0]  probe_state,
    output wire [3:0]  probe_current_t,
    output wire        probe_early_exit,
    output wire [1:0]  probe_final_class,
    output wire [7:0]  probe_spikes_0,
    output wire [7:0]  probe_spikes_1,
    output wire [15:0] probe_power_mw,
    output wire [31:0] probe_energy_pj,
    output wire [15:0] probe_sops_count,
    output wire [7:0]  probe_sparsity_pct
);

    `include "ssan_params.vh"

    // --------------------------------------------------------------------------
    // 1. ROM & ON-CHIP MEMORIES
    // --------------------------------------------------------------------------
    localparam [12:0] ADDR_C2_BASE    = 13'd0;
    localparam [12:0] ADDR_C3_BASE    = 13'd96;
    localparam [12:0] ADDR_Q_BASE     = 13'd192;
    localparam [12:0] ADDR_K_BASE     = 13'd224;
    localparam [12:0] ADDR_V_BASE     = 13'd256;
    localparam [12:0] ADDR_S1_BASE    = 13'd288;
    localparam [12:0] ADDR_S2_L1_BASE = 13'd640;
    localparam [12:0] ADDR_S2_L2_BASE = 13'd4864;
    localparam [12:0] ADDR_S2_RR_BASE = 13'd4960;

    localparam [11:0] MEM_M1_BASE   = 12'd0;
    localparam [11:0] MEM_M2_BASE   = 12'd1440;
    localparam [11:0] MEM_M3_BASE   = 12'd2160;
    localparam [11:0] MEM_MQ_BASE   = 12'd2512;
    localparam [11:0] MEM_MK_BASE   = 12'd2864;
    localparam [11:0] MEM_MV_BASE   = 12'd3216;
    localparam [11:0] MEM_MSSA_BASE = 12'd3568;

    localparam signed [23:0] V_TH = 24'sd256;

    (* rom_style = "block" *) reg [63:0] weight_rom [0:8191];
    initial begin
        $readmemh(HEX_WEIGHT_FILE, weight_rom);
    end
    reg  [12:0] rom_addr;
    reg  [63:0] rom_dout;
    always @(posedge clk) begin
        rom_dout <= weight_rom[rom_addr];
    end

    // Static Conv1+MaxPool map: 1440 x 24-bit signed
    (* ram_style = "block" *) reg signed [23:0] c1_map [0:1439];
    reg  [10:0] c1_addr;
    reg         c1_we;
    reg  signed [23:0] c1_din;
    reg  signed [23:0] c1_dout;
    always @(posedge clk) begin
        if (c1_we) c1_map[c1_addr] <= c1_din;
        c1_dout <= c1_map[c1_addr];
    end

    // Backbone LIF membranes: 3920 x 24-bit signed
    (* ram_style = "block" *) reg signed [23:0] mem_buf [0:3919];
    reg  [11:0] mb_addr;
    reg         mb_we;
    reg  signed [23:0] mb_din;
    reg  signed [23:0] mb_dout;
    always @(posedge clk) begin
        if (mb_we) mem_buf[mb_addr] <= mb_din;
        mb_dout <= mem_buf[mb_addr];
    end

    // Input buffers
    reg signed [7:0] wf_mem [0:179];
    reg signed [7:0] rr_mem [0:5];

    // Binary spike buffers & 3-bit spike count accumulator for SSA output
    reg [15:0] spk1 [0:89];
    reg [15:0] spk2 [0:44];
    reg [15:0] spk3 [0:21];
    reg [15:0] sq   [0:21];
    reg [15:0] sk   [0:21];
    reg [15:0] sv   [0:21];
    reg [15:0] spk_ssa [0:21];
    reg [2:0]  spk_ssa_sum [0:351];

    // Stage-1 & Stage-2 head memories
    reg signed [23:0] mem_s1 [0:1];
    reg signed [23:0] s1_rr_cur [0:1];
    reg signed [23:0] s2_rr_cur [0:95];
    reg        [7:0]  h_uint8   [0:95];
    reg signed [23:0] s2_logits [0:3];

    // --------------------------------------------------------------------------
    // 2. HELPERS (NO DSPs)
    // --------------------------------------------------------------------------
    (* use_dsp = "no" *)
    function signed [23:0] mul_s8_s8;
        input signed [7:0] a;
        input signed [7:0] b;
        reg signed [15:0] p;
        begin
            p = a * b;
            mul_s8_s8 = {{8{p[15]}}, p};
        end
    endfunction

    (* use_dsp = "no" *)
    function signed [23:0] mul_u8_s8;
        input [7:0] u;
        input signed [7:0] w;
        reg signed [8:0] su;
        reg signed [16:0] p;
        begin
            su = {1'b0, u};
            p = su * w;
            mul_u8_s8 = {{7{p[16]}}, p};
        end
    endfunction

    function [4:0] popcnt16;
        input [15:0] v;
        integer b;
        reg [4:0] s;
        begin
            s = 5'd0;
            for (b = 0; b < 16; b = b + 1)
                s = s + {4'd0, v[b]};
            popcnt16 = s;
        end
    endfunction

    // --------------------------------------------------------------------------
    // 3. FSM STATES & REGISTERS
    // --------------------------------------------------------------------------
    localparam [4:0]
        ST_IDLE         = 5'd0,
        ST_CLR_MEM      = 5'd1,
        ST_READ_IN      = 5'd2,
        ST_RR_INIT      = 5'd3,
        ST_CONV1        = 5'd4,
        ST_LIF1         = 5'd5,
        ST_CONV2_MAC    = 5'd6,
        ST_CONV2_LIF    = 5'd7,
        ST_CONV3_MAC    = 5'd8,
        ST_CONV3_LIF    = 5'd9,
        ST_QKV_MAC      = 5'd10,
        ST_QKV_LIF      = 5'd11,
        ST_SSA_CALC     = 5'd12,
        ST_SSA_LIF      = 5'd13,
        ST_S1_MAC       = 5'd14,
        ST_S1_EVAL      = 5'd15,
        ST_S2_L1_BP     = 5'd16,
        ST_S2_L1_ACT    = 5'd17,
        ST_S2_L2_MAC    = 5'd18,
        ST_FINAL        = 5'd19,
        ST_WRITE_OUT    = 5'd20;

    reg [4:0]  state;
    reg [7:0]  in_cnt;
    reg [11:0] clr_idx;
    reg [3:0]  cur_t;
    reg [3:0]  timesteps_exec;
    reg        early_exit;
    reg [1:0]  stage1_pred;
    reg [1:0]  final_class_id;
    reg [3:0]  s1_accum_0;
    reg [3:0]  s1_accum_1;

    reg [19:0] total_sops;
    reg [15:0] active_spk;
    reg [15:0] total_evals;
    reg [7:0]  sparsity_pct;

    reg [7:0]  idx_c;
    reg [7:0]  idx_p;
    reg [2:0]  idx_k;
    reg        idx_m;
    reg [1:0]  qkv_sel;
    reg [1:0]  bp_idx;
    reg [8:0]  mac_step;
    reg [1:0]  sub_cyc;
    reg        pipe1_valid, pipe2_valid;
    reg        pipe1_spk,   pipe2_spk;
    reg [7:0]  pipe1_u8,    pipe2_u8;

    reg signed [23:0] acc8 [0:7];
    reg signed [23:0] s2_bp_acc [0:7];
    reg signed [23:0] mp8  [0:7];
    reg signed [23:0] acc16 [0:15];
    reg signed [23:0] c1_acc;
    reg signed [23:0] c1_m0;

    integer ii;
    assign s_axis_tready = (state == ST_READ_IN);

    wire signed [7:0] rom_b0 = rom_dout[7:0];
    wire signed [7:0] rom_b1 = rom_dout[15:8];
    wire signed [7:0] rom_b2 = rom_dout[23:16];
    wire signed [7:0] rom_b3 = rom_dout[31:24];
    wire signed [7:0] rom_b4 = rom_dout[39:32];
    wire signed [7:0] rom_b5 = rom_dout[47:40];
    wire signed [7:0] rom_b6 = rom_dout[55:48];
    wire signed [7:0] rom_b7 = rom_dout[63:56];

    reg signed [23:0] tmp_next_mem;
    reg signed [23:0] tmp_cur;
    reg signed [23:0] tmp_shifted;
    reg signed [8:0]  tmp_pos;
    reg [4:0]         tmp_attn;
    reg [8:0]         tmp_flat_idx;
    reg [3:0]         tmp_rr_grp;
    reg [2:0]         tmp_rr_j;
    reg               tmp_fire;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state          <= ST_IDLE;
            in_cnt         <= 8'd0;
            clr_idx        <= 12'd0;
            cur_t          <= 4'd0;
            timesteps_exec <= 4'd0;
            early_exit     <= 1'b0;
            stage1_pred    <= 2'd0;
            final_class_id <= 2'd0;
            s1_accum_0     <= 4'd0;
            s1_accum_1     <= 4'd0;
            total_sops     <= 16'd0;
            active_spk     <= 16'd0;
            total_evals    <= 16'd0;
            sparsity_pct   <= 8'd0;
            m_axis_tvalid  <= 1'b0;
            m_axis_tlast   <= 1'b0;
            m_axis_tdata   <= 32'd0;
            c1_we          <= 1'b0;
            mb_we          <= 1'b0;
            c1_addr        <= 11'd0;
            mb_addr        <= 12'd0;
            rom_addr       <= 13'd0;
            sub_cyc        <= 2'd0;
            pipe1_valid    <= 1'b0;
            pipe2_valid    <= 1'b0;
            pipe1_spk      <= 1'b0;
            pipe2_spk      <= 1'b0;
            pipe1_u8       <= 8'd0;
            pipe2_u8       <= 8'd0;
            for (ii = 0; ii < 8; ii = ii + 1) begin
                acc8[ii]      <= 24'sd0;
                s2_bp_acc[ii] <= 24'sd0;
                mp8[ii]       <= 24'sd0;
            end
            for (ii = 0; ii < 16; ii = ii + 1) acc16[ii] <= 24'sd0;
            for (ii = 0; ii < 4; ii = ii + 1) s2_logits[ii] <= 24'sd0;
        end else begin
            c1_we <= 1'b0;
            mb_we <= 1'b0;

            case (state)
                ST_IDLE: begin
                    m_axis_tvalid  <= 1'b0;
                    m_axis_tlast   <= 1'b0;
                    in_cnt         <= 8'd0;
                    clr_idx        <= 12'd0;
                    cur_t          <= 4'd0;
                    timesteps_exec <= 4'd0;
                    early_exit     <= 1'b0;
                    stage1_pred    <= 2'd0;
                    final_class_id <= 2'd0;
                    s1_accum_0     <= 4'd0;
                    s1_accum_1     <= 4'd0;
                    total_sops     <= 16'd0;
                    active_spk     <= 16'd0;
                    total_evals    <= 16'd0;
                    sparsity_pct   <= 8'd0;
                    mem_s1[0]      <= 24'sd0;
                    mem_s1[1]      <= 24'sd0;
                    for (ii = 0; ii < 96; ii = ii + 1) s2_rr_cur[ii] <= 24'sd0;
                    for (ii = 0; ii < 352; ii = ii + 1) spk_ssa_sum[ii] <= 3'd0;
                    for (ii = 0; ii < 4; ii = ii + 1) s2_logits[ii] <= 24'sd0;
                    state <= ST_CLR_MEM;
                end

                ST_CLR_MEM: begin
                    mb_we   <= 1'b1;
                    mb_addr <= clr_idx;
                    mb_din  <= 24'sd0;
                    if (clr_idx == 12'd3919) begin
                        clr_idx <= 12'd0;
                        state   <= ST_READ_IN;
                    end else begin
                        clr_idx <= clr_idx + 12'd1;
                    end
                end

                ST_READ_IN: begin
                    if (s_axis_tvalid && s_axis_tready) begin
                        if (in_cnt < WAVEFORM_LEN)
                            wf_mem[in_cnt] <= s_axis_tdata[7:0];
                        else
                            rr_mem[in_cnt - WAVEFORM_LEN] <= s_axis_tdata[7:0];

                        if (in_cnt == INPUT_DIM - 1 || s_axis_tlast) begin
                            in_cnt   <= 8'd0;
                            mac_step <= 9'd0;
                            sub_cyc  <= 2'd0;
                            s1_rr_cur[0] <= 24'sd0;
                            s1_rr_cur[1] <= 24'sd0;
                            state    <= ST_RR_INIT;
                        end else begin
                            in_cnt <= in_cnt + 8'd1;
                        end
                    end
                end

                ST_RR_INIT: begin
                    if (mac_step < 9'd12) begin
                        if (mac_step < 9'd6)
                            s1_rr_cur[0] <= s1_rr_cur[0] + mul_s8_s8(rr_mem[mac_step[2:0]], get_s1_rr_w(mac_step[3:0]));
                        else
                            s1_rr_cur[1] <= s1_rr_cur[1] + mul_s8_s8(rr_mem[mac_step - 9'd6], get_s1_rr_w(mac_step[3:0]));
                        mac_step <= mac_step + 9'd1;
                        sub_cyc  <= 2'd0;
                    end else if (mac_step == 9'd12) begin
                        s1_rr_cur[0] <= (s1_rr_cur[0] <<< S1_RR_SH) >>> 4;
                        s1_rr_cur[1] <= (s1_rr_cur[1] <<< S1_RR_SH) >>> 4;
                        rom_addr     <= ADDR_S2_RR_BASE;
                        mac_step     <= 9'd13;
                        sub_cyc      <= 2'd0;
                    end else begin
                        if (sub_cyc == 2'd0) begin
                            sub_cyc <= 2'd1;
                        end else begin
                            tmp_flat_idx = mac_step - 9'd13;
                            if (tmp_flat_idx < 9'd6)       begin tmp_rr_grp = 4'd0;  tmp_rr_j = tmp_flat_idx[2:0]; end
                            else if (tmp_flat_idx < 9'd12) begin tmp_rr_grp = 4'd1;  tmp_rr_j = tmp_flat_idx - 9'd6; end
                            else if (tmp_flat_idx < 9'd18) begin tmp_rr_grp = 4'd2;  tmp_rr_j = tmp_flat_idx - 9'd12; end
                            else if (tmp_flat_idx < 9'd24) begin tmp_rr_grp = 4'd3;  tmp_rr_j = tmp_flat_idx - 9'd18; end
                            else if (tmp_flat_idx < 9'd30) begin tmp_rr_grp = 4'd4;  tmp_rr_j = tmp_flat_idx - 9'd24; end
                            else if (tmp_flat_idx < 9'd36) begin tmp_rr_grp = 4'd5;  tmp_rr_j = tmp_flat_idx - 9'd30; end
                            else if (tmp_flat_idx < 9'd42) begin tmp_rr_grp = 4'd6;  tmp_rr_j = tmp_flat_idx - 9'd36; end
                            else if (tmp_flat_idx < 9'd48) begin tmp_rr_grp = 4'd7;  tmp_rr_j = tmp_flat_idx - 9'd42; end
                            else if (tmp_flat_idx < 9'd54) begin tmp_rr_grp = 4'd8;  tmp_rr_j = tmp_flat_idx - 9'd48; end
                            else if (tmp_flat_idx < 9'd60) begin tmp_rr_grp = 4'd9;  tmp_rr_j = tmp_flat_idx - 9'd54; end
                            else if (tmp_flat_idx < 9'd66) begin tmp_rr_grp = 4'd10; tmp_rr_j = tmp_flat_idx - 9'd60; end
                            else                           begin tmp_rr_grp = 4'd11; tmp_rr_j = tmp_flat_idx - 9'd66; end

                            s2_rr_cur[{tmp_rr_grp, 3'd0}] <= s2_rr_cur[{tmp_rr_grp, 3'd0}] + mul_s8_s8(rr_mem[tmp_rr_j], rom_b0);
                            s2_rr_cur[{tmp_rr_grp, 3'd1}] <= s2_rr_cur[{tmp_rr_grp, 3'd1}] + mul_s8_s8(rr_mem[tmp_rr_j], rom_b1);
                            s2_rr_cur[{tmp_rr_grp, 3'd2}] <= s2_rr_cur[{tmp_rr_grp, 3'd2}] + mul_s8_s8(rr_mem[tmp_rr_j], rom_b2);
                            s2_rr_cur[{tmp_rr_grp, 3'd3}] <= s2_rr_cur[{tmp_rr_grp, 3'd3}] + mul_s8_s8(rr_mem[tmp_rr_j], rom_b3);
                            s2_rr_cur[{tmp_rr_grp, 3'd4}] <= s2_rr_cur[{tmp_rr_grp, 3'd4}] + mul_s8_s8(rr_mem[tmp_rr_j], rom_b4);
                            s2_rr_cur[{tmp_rr_grp, 3'd5}] <= s2_rr_cur[{tmp_rr_grp, 3'd5}] + mul_s8_s8(rr_mem[tmp_rr_j], rom_b5);
                            s2_rr_cur[{tmp_rr_grp, 3'd6}] <= s2_rr_cur[{tmp_rr_grp, 3'd6}] + mul_s8_s8(rr_mem[tmp_rr_j], rom_b6);
                            s2_rr_cur[{tmp_rr_grp, 3'd7}] <= s2_rr_cur[{tmp_rr_grp, 3'd7}] + mul_s8_s8(rr_mem[tmp_rr_j], rom_b7);

                            if (mac_step == 9'd84) begin
                                idx_c  <= 8'd0;
                                idx_p  <= 8'd0;
                                idx_m  <= 1'b0;
                                idx_k  <= 3'd0;
                                c1_acc <= 24'sd0;
                                state  <= ST_CONV1;
                            end else begin
                                mac_step <= mac_step + 9'd1;
                                rom_addr <= ADDR_S2_RR_BASE + (mac_step - 9'd12);
                                sub_cyc  <= 2'd0;
                            end
                        end
                    end
                end

                ST_CONV1: begin
                    tmp_pos = $signed({1'b0, idx_p, idx_m}) + $signed({6'b0, idx_k}) - 9'sd2;
                    if (tmp_pos >= 9'sd0 && tmp_pos < 9'sd180)
                        tmp_cur = mul_s8_s8(wf_mem[tmp_pos[7:0]], get_c1_w(idx_c[3:0] * 7'd5 + {4'd0, idx_k}));
                    else
                        tmp_cur = 24'sd0;

                    if (idx_k < 3'd4) begin
                        c1_acc <= c1_acc + tmp_cur;
                        idx_k  <= idx_k + 3'd1;
                    end else begin
                        tmp_shifted = (((c1_acc + tmp_cur) <<< C1_SH) >>> 4) + get_b1(idx_c[3:0]);
                        c1_acc <= 24'sd0;
                        idx_k  <= 3'd0;
                        if (idx_m == 1'b0) begin
                            c1_m0 <= tmp_shifted;
                            idx_m <= 1'b1;
                        end else begin
                            c1_we   <= 1'b1;
                            c1_addr <= (idx_c[3:0] * 11'd90) + {3'd0, idx_p};
                            c1_din  <= (c1_m0 > tmp_shifted) ? c1_m0 : tmp_shifted;
                            idx_m   <= 1'b0;
                            if (idx_p == 8'd89) begin
                                idx_p <= 8'd0;
                                if (idx_c == 8'd15) begin
                                    idx_c   <= 8'd0;
                                    sub_cyc <= 2'd0;
                                    c1_addr <= 11'd0;
                                    mb_addr <= MEM_M1_BASE;
                                    state   <= ST_LIF1;
                                end else begin
                                    idx_c <= idx_c + 8'd1;
                                end
                            end else begin
                                idx_p <= idx_p + 8'd1;
                            end
                        end
                    end
                end

                ST_LIF1: begin
                    if (sub_cyc == 2'd0) begin
                        c1_addr <= (idx_c[3:0] * 11'd90) + {3'd0, idx_p};
                        mb_addr <= MEM_M1_BASE + (idx_c[3:0] * 12'd90) + {4'd0, idx_p};
                        sub_cyc <= 2'd1;
                    end else if (sub_cyc == 2'd1) begin
                        sub_cyc <= 2'd2;
                    end else begin
                        tmp_next_mem = mb_dout - (mb_dout >>> 3) + c1_dout;
                        tmp_fire     = (tmp_next_mem >= V_TH);
                        mb_we        <= 1'b1;
                        mb_addr      <= MEM_M1_BASE + (idx_c[3:0] * 12'd90) + {4'd0, idx_p};
                        mb_din       <= tmp_fire ? (tmp_next_mem - V_TH) : tmp_next_mem;
                        spk1[idx_p][idx_c[3:0]] <= tmp_fire;

                        total_evals <= total_evals + 16'd1;
                        if (tmp_fire) begin
                            active_spk <= active_spk + 16'd1;
                            total_sops <= total_sops + 16'd48;
                        end

                        sub_cyc <= 2'd0;
                        if (idx_p == 8'd89) begin
                            idx_p <= 8'd0;
                            if (idx_c == 8'd15) begin
                                idx_c       <= 8'd0;
                                idx_p       <= 8'd0;
                                idx_m       <= 1'b0;
                                mac_step    <= 9'd0;
                                pipe1_valid <= 1'b0;
                                pipe2_valid <= 1'b0;
                                for (ii = 0; ii < 8; ii = ii + 1) acc8[ii] <= 24'sd0;
                                state <= ST_CONV2_MAC;
                            end else begin
                                idx_c <= idx_c + 8'd1;
                            end
                        end else begin
                            idx_p <= idx_p + 8'd1;
                        end
                    end
                end

                ST_CONV2_MAC: begin
                    pipe2_valid <= pipe1_valid;
                    pipe2_spk   <= pipe1_spk;
                    if (pipe2_valid && pipe2_spk) begin
                        acc8[0] <= acc8[0] + {{16{rom_b0[7]}}, rom_b0};
                        acc8[1] <= acc8[1] + {{16{rom_b1[7]}}, rom_b1};
                        acc8[2] <= acc8[2] + {{16{rom_b2[7]}}, rom_b2};
                        acc8[3] <= acc8[3] + {{16{rom_b3[7]}}, rom_b3};
                        acc8[4] <= acc8[4] + {{16{rom_b4[7]}}, rom_b4};
                        acc8[5] <= acc8[5] + {{16{rom_b5[7]}}, rom_b5};
                        acc8[6] <= acc8[6] + {{16{rom_b6[7]}}, rom_b6};
                        acc8[7] <= acc8[7] + {{16{rom_b7[7]}}, rom_b7};
                    end
                    if (mac_step < 9'd48) begin
                        rom_addr    <= ADDR_C2_BASE + (mac_step[5:0] * 13'd2) + {12'd0, idx_c[0]};
                        tmp_pos     = $signed({1'b0, idx_p[6:0], idx_m}) + $signed({7'b0, mac_step[5:4]}) - 9'sd1;
                        pipe1_spk   <= (tmp_pos >= 9'sd0 && tmp_pos < 9'sd90) ? spk1[tmp_pos[6:0]][mac_step[3:0]] : 1'b0;
                        pipe1_valid <= 1'b1;
                        mac_step    <= mac_step + 9'd1;
                    end else if (pipe1_valid || pipe2_valid) begin
                        pipe1_valid <= 1'b0;
                    end else begin
                        for (ii = 0; ii < 8; ii = ii + 1) begin
                            tmp_cur = (acc8[ii] <<< C2_SH) + get_c2_b({idx_c[0], ii[2:0]});
                            if (idx_m == 1'b0)
                                mp8[ii] <= tmp_cur;
                            else if (tmp_cur > mp8[ii])
                                mp8[ii] <= tmp_cur;
                            acc8[ii] <= 24'sd0;
                        end
                        mac_step <= 9'd0;
                        if (idx_m == 1'b0) begin
                            idx_m <= 1'b1;
                        end else begin
                            idx_m   <= 1'b0;
                            idx_k   <= 3'd0;
                            sub_cyc <= 2'd0;
                            state   <= ST_CONV2_LIF;
                        end
                    end
                end

                ST_CONV2_LIF: begin
                    if (sub_cyc == 2'd0) begin
                        mb_addr <= MEM_M2_BASE + (({idx_c[0], idx_k}) * 12'd45) + {4'd0, idx_p};
                        sub_cyc <= 2'd1;
                    end else if (sub_cyc == 2'd1) begin
                        sub_cyc <= 2'd2;
                    end else begin
                        tmp_next_mem = mb_dout - (mb_dout >>> 3) + mp8[idx_k];
                        tmp_fire     = (tmp_next_mem >= V_TH);
                        mb_we        <= 1'b1;
                        mb_addr      <= MEM_M2_BASE + (({idx_c[0], idx_k}) * 12'd45) + {4'd0, idx_p};
                        mb_din       <= tmp_fire ? (tmp_next_mem - V_TH) : tmp_next_mem;
                        spk2[idx_p][{idx_c[0], idx_k}] <= tmp_fire;

                        total_evals <= total_evals + 16'd1;
                        if (tmp_fire) begin
                            active_spk <= active_spk + 16'd1;
                            total_sops <= total_sops + 16'd48;
                        end

                        sub_cyc <= 2'd0;
                        if (idx_k == 3'd7) begin
                            idx_k <= 3'd0;
                            if (idx_p == 8'd44) begin
                                idx_p <= 8'd0;
                                if (idx_c == 8'd1) begin
                                    idx_c       <= 8'd0;
                                    idx_p       <= 8'd0;
                                    idx_m       <= 1'b0;
                                    mac_step    <= 9'd0;
                                    pipe1_valid <= 1'b0;
                                    pipe2_valid <= 1'b0;
                                    state       <= ST_CONV3_MAC;
                                end else begin
                                    idx_c <= 8'd1;
                                    state <= ST_CONV2_MAC;
                                end
                            end else begin
                                idx_p <= idx_p + 8'd1;
                                state <= ST_CONV2_MAC;
                            end
                        end else begin
                            idx_k <= idx_k + 3'd1;
                        end
                    end
                end

                ST_CONV3_MAC: begin
                    pipe2_valid <= pipe1_valid;
                    pipe2_spk   <= pipe1_spk;
                    if (pipe2_valid && pipe2_spk) begin
                        acc8[0] <= acc8[0] + {{16{rom_b0[7]}}, rom_b0};
                        acc8[1] <= acc8[1] + {{16{rom_b1[7]}}, rom_b1};
                        acc8[2] <= acc8[2] + {{16{rom_b2[7]}}, rom_b2};
                        acc8[3] <= acc8[3] + {{16{rom_b3[7]}}, rom_b3};
                        acc8[4] <= acc8[4] + {{16{rom_b4[7]}}, rom_b4};
                        acc8[5] <= acc8[5] + {{16{rom_b5[7]}}, rom_b5};
                        acc8[6] <= acc8[6] + {{16{rom_b6[7]}}, rom_b6};
                        acc8[7] <= acc8[7] + {{16{rom_b7[7]}}, rom_b7};
                    end
                    if (mac_step < 9'd48) begin
                        rom_addr    <= ADDR_C3_BASE + (mac_step[5:0] * 13'd2) + {12'd0, idx_c[0]};
                        tmp_pos     = $signed({1'b0, idx_p[6:0], idx_m}) + $signed({7'b0, mac_step[5:4]}) - 9'sd1;
                        pipe1_spk   <= (tmp_pos >= 9'sd0 && tmp_pos < 9'sd45) ? spk2[tmp_pos[5:0]][mac_step[3:0]] : 1'b0;
                        pipe1_valid <= 1'b1;
                        mac_step    <= mac_step + 9'd1;
                    end else if (pipe1_valid || pipe2_valid) begin
                        pipe1_valid <= 1'b0;
                    end else begin
                        for (ii = 0; ii < 8; ii = ii + 1) begin
                            tmp_cur = (acc8[ii] <<< C3_SH) + get_c3_b({idx_c[0], ii[2:0]});
                            if (idx_m == 1'b0)
                                mp8[ii] <= tmp_cur;
                            else if (tmp_cur > mp8[ii])
                                mp8[ii] <= tmp_cur;
                            acc8[ii] <= 24'sd0;
                        end
                        mac_step <= 9'd0;
                        if (idx_m == 1'b0) begin
                            idx_m <= 1'b1;
                        end else begin
                            idx_m   <= 1'b0;
                            idx_k   <= 3'd0;
                            sub_cyc <= 2'd0;
                            state   <= ST_CONV3_LIF;
                        end
                    end
                end

                ST_CONV3_LIF: begin
                    if (sub_cyc == 2'd0) begin
                        mb_addr <= MEM_M3_BASE + (({idx_c[0], idx_k}) * 12'd22) + {4'd0, idx_p};
                        sub_cyc <= 2'd1;
                    end else if (sub_cyc == 2'd1) begin
                        sub_cyc <= 2'd2;
                    end else begin
                        tmp_next_mem = mb_dout - (mb_dout >>> 3) + mp8[idx_k];
                        tmp_fire     = (tmp_next_mem >= V_TH);
                        mb_we        <= 1'b1;
                        mb_addr      <= MEM_M3_BASE + (({idx_c[0], idx_k}) * 12'd22) + {4'd0, idx_p};
                        mb_din       <= tmp_fire ? (tmp_next_mem - V_TH) : tmp_next_mem;
                        spk3[idx_p][{idx_c[0], idx_k}] <= tmp_fire;

                        total_evals <= total_evals + 16'd1;
                        if (tmp_fire) begin
                            active_spk <= active_spk + 16'd1;
                            total_sops <= total_sops + 16'd48;
                        end

                        sub_cyc <= 2'd0;
                        if (idx_k == 3'd7) begin
                            idx_k <= 3'd0;
                            if (idx_p == 8'd21) begin
                                idx_p <= 8'd0;
                                if (idx_c == 8'd1) begin
                                    idx_c       <= 8'd0;
                                    idx_p       <= 8'd0;
                                    qkv_sel     <= 2'd0;
                                    mac_step    <= 9'd0;
                                    pipe1_valid <= 1'b0;
                                    pipe2_valid <= 1'b0;
                                    state       <= ST_QKV_MAC;
                                end else begin
                                    idx_c <= 8'd1;
                                    state <= ST_CONV3_MAC;
                                end
                            end else begin
                                idx_p <= idx_p + 8'd1;
                                state <= ST_CONV3_MAC;
                            end
                        end else begin
                            idx_k <= idx_k + 3'd1;
                        end
                    end
                end

                ST_QKV_MAC: begin
                    pipe2_valid <= pipe1_valid;
                    pipe2_spk   <= pipe1_spk;
                    if (pipe2_valid && pipe2_spk) begin
                        acc8[0] <= acc8[0] + {{16{rom_b0[7]}}, rom_b0};
                        acc8[1] <= acc8[1] + {{16{rom_b1[7]}}, rom_b1};
                        acc8[2] <= acc8[2] + {{16{rom_b2[7]}}, rom_b2};
                        acc8[3] <= acc8[3] + {{16{rom_b3[7]}}, rom_b3};
                        acc8[4] <= acc8[4] + {{16{rom_b4[7]}}, rom_b4};
                        acc8[5] <= acc8[5] + {{16{rom_b5[7]}}, rom_b5};
                        acc8[6] <= acc8[6] + {{16{rom_b6[7]}}, rom_b6};
                        acc8[7] <= acc8[7] + {{16{rom_b7[7]}}, rom_b7};
                    end
                    if (mac_step < 9'd16) begin
                        if (qkv_sel == 2'd0)      rom_addr <= ADDR_Q_BASE + (mac_step[3:0] * 13'd2) + {12'd0, idx_c[0]};
                        else if (qkv_sel == 2'd1) rom_addr <= ADDR_K_BASE + (mac_step[3:0] * 13'd2) + {12'd0, idx_c[0]};
                        else                      rom_addr <= ADDR_V_BASE + (mac_step[3:0] * 13'd2) + {12'd0, idx_c[0]};
                        pipe1_spk   <= spk3[idx_p[4:0]][mac_step[3:0]];
                        pipe1_valid <= 1'b1;
                        mac_step    <= mac_step + 9'd1;
                    end else if (pipe1_valid || pipe2_valid) begin
                        pipe1_valid <= 1'b0;
                    end else begin
                        for (ii = 0; ii < 8; ii = ii + 1) begin
                            if (qkv_sel == 2'd0)      mp8[ii] <= (acc8[ii] <<< Q_SH) + get_q_b({idx_c[0], ii[2:0]});
                            else if (qkv_sel == 2'd1) mp8[ii] <= (acc8[ii] <<< K_SH) + get_k_b({idx_c[0], ii[2:0]});
                            else                      mp8[ii] <= (acc8[ii] <<< V_SH) + get_v_b({idx_c[0], ii[2:0]});
                            acc8[ii] <= 24'sd0;
                        end
                        mac_step <= 9'd0;
                        idx_k    <= 3'd0;
                        sub_cyc  <= 2'd0;
                        state    <= ST_QKV_LIF;
                    end
                end

                ST_QKV_LIF: begin
                    if (sub_cyc == 2'd0) begin
                        if (qkv_sel == 2'd0)      mb_addr <= MEM_MQ_BASE + (({idx_c[0], idx_k}) * 12'd22) + {4'd0, idx_p};
                        else if (qkv_sel == 2'd1) mb_addr <= MEM_MK_BASE + (({idx_c[0], idx_k}) * 12'd22) + {4'd0, idx_p};
                        else                      mb_addr <= MEM_MV_BASE + (({idx_c[0], idx_k}) * 12'd22) + {4'd0, idx_p};
                        sub_cyc <= 2'd1;
                    end else if (sub_cyc == 2'd1) begin
                        sub_cyc <= 2'd2;
                    end else begin
                        tmp_next_mem = mb_dout - (mb_dout >>> 3) + mp8[idx_k];
                        tmp_fire     = (tmp_next_mem >= V_TH);
                        mb_we        <= 1'b1;
                        if (qkv_sel == 2'd0) begin
                            mb_addr <= MEM_MQ_BASE + (({idx_c[0], idx_k}) * 12'd22) + {4'd0, idx_p};
                            sq[idx_p][{idx_c[0], idx_k}] <= tmp_fire;
                        end else if (qkv_sel == 2'd1) begin
                            mb_addr <= MEM_MK_BASE + (({idx_c[0], idx_k}) * 12'd22) + {4'd0, idx_p};
                            sk[idx_p][{idx_c[0], idx_k}] <= tmp_fire;
                        end else begin
                            mb_addr <= MEM_MV_BASE + (({idx_c[0], idx_k}) * 12'd22) + {4'd0, idx_p};
                            sv[idx_p][{idx_c[0], idx_k}] <= tmp_fire;
                        end
                        mb_din <= tmp_fire ? (tmp_next_mem - V_TH) : tmp_next_mem;

                        total_evals <= total_evals + 16'd1;
                        if (tmp_fire) active_spk <= active_spk + 16'd1;

                        sub_cyc <= 2'd0;
                        if (idx_k == 3'd7) begin
                            idx_k <= 3'd0;
                            if (idx_p == 8'd21) begin
                                idx_p <= 8'd0;
                                if (idx_c == 8'd1) begin
                                    idx_c <= 8'd0;
                                    if (qkv_sel == 2'd2) begin
                                        idx_p    <= 8'd0;
                                        mac_step <= 9'd0;
                                        for (ii = 0; ii < 16; ii = ii + 1) acc16[ii] <= 24'sd0;
                                        state <= ST_SSA_CALC;
                                    end else begin
                                        qkv_sel <= qkv_sel + 2'd1;
                                        state   <= ST_QKV_MAC;
                                    end
                                end else begin
                                    idx_c <= 8'd1;
                                    state <= ST_QKV_MAC;
                                end
                            end else begin
                                idx_p <= idx_p + 8'd1;
                                state <= ST_QKV_MAC;
                            end
                        end else begin
                            idx_k <= idx_k + 3'd1;
                        end
                    end
                end

                // SSA: idx_p (0..21), mac_step = j (0..21) -> updates spk_ssa[idx_p][0..15]
                ST_SSA_CALC: begin
                    if (mac_step < 9'd22) begin
                        tmp_attn = popcnt16(sq[idx_p[4:0]] & sk[mac_step[4:0]]);
                        for (ii = 0; ii < 16; ii = ii + 1) begin
                            if (sv[mac_step[4:0]][ii])
                                acc16[ii] <= acc16[ii] + {19'd0, tmp_attn};
                        end
                        mac_step <= mac_step + 9'd1;
                    end else begin
                        idx_c   <= 8'd0;
                        sub_cyc <= 2'd0;
                        state   <= ST_SSA_LIF;
                    end
                end

                ST_SSA_LIF: begin
                    if (sub_cyc == 2'd0) begin
                        mb_addr <= MEM_MSSA_BASE + (idx_c[3:0] * 12'd22) + {4'd0, idx_p};
                        sub_cyc <= 2'd1;
                    end else if (sub_cyc == 2'd1) begin
                        sub_cyc <= 2'd2;
                    end else begin
                        tmp_cur      = (spk3[idx_p[4:0]][idx_c[3:0]] ? 24'sd128 : 24'sd0) +
                                       (acc16[idx_c[3:0]] <<< 2) + get_ssa_b(idx_c[3:0]);
                        tmp_next_mem = mb_dout - (mb_dout >>> 3) + tmp_cur;
                        tmp_fire     = (tmp_next_mem >= V_TH);
                        mb_we        <= 1'b1;
                        mb_addr      <= MEM_MSSA_BASE + (idx_c[3:0] * 12'd22) + {4'd0, idx_p};
                        mb_din       <= tmp_fire ? (tmp_next_mem - V_TH) : tmp_next_mem;
                        spk_ssa[idx_p[4:0]][idx_c[3:0]] <= tmp_fire;

                        if (tmp_fire) begin
                            spk_ssa_sum[(idx_c[3:0] * 9'd22) + {1'b0, idx_p}] <=
                                spk_ssa_sum[(idx_c[3:0] * 9'd22) + {1'b0, idx_p}] + 3'd1;
                            active_spk <= active_spk + 16'd1;
                            total_sops <= total_sops + 16'd98;
                        end
                        total_evals <= total_evals + 16'd1;

                        sub_cyc <= 2'd0;
                        if (idx_c == 8'd15) begin
                            idx_c <= 8'd0;
                            for (ii = 0; ii < 16; ii = ii + 1) acc16[ii] <= 24'sd0;
                            mac_step <= 9'd0;
                            if (idx_p == 8'd21) begin
                                idx_p       <= 8'd0;
                                pipe1_valid <= 1'b0;
                                pipe2_valid <= 1'b0;
                                acc8[0]     <= 24'sd0;
                                acc8[1]     <= 24'sd0;
                                state       <= ST_S1_MAC;
                            end else begin
                                idx_p <= idx_p + 8'd1;
                                state <= ST_SSA_CALC;
                            end
                        end else begin
                            idx_c <= idx_c + 8'd1;
                        end
                    end
                end

                // Stage-1 Head: 352 spikes -> 2
                ST_S1_MAC: begin
                    pipe2_valid <= pipe1_valid;
                    pipe2_spk   <= pipe1_spk;
                    if (pipe2_valid && pipe2_spk) begin
                        acc8[0] <= acc8[0] + {{16{rom_b0[7]}}, rom_b0};
                        acc8[1] <= acc8[1] + {{16{rom_b1[7]}}, rom_b1};
                    end
                    if (mac_step < 9'd352) begin
                        rom_addr    <= ADDR_S1_BASE + {4'd0, mac_step};
                        // flat index = c * 22 + p: mac_step / 22 -> c, mac_step % 22 -> p
                        // Even simpler: use idx_c (0..15) and idx_p (0..21)!
                        pipe1_spk   <= spk_ssa[idx_p[4:0]][idx_c[3:0]];
                        pipe1_valid <= 1'b1;
                        mac_step    <= mac_step + 9'd1;
                        if (idx_p == 8'd21) begin
                            idx_p <= 8'd0;
                            idx_c <= idx_c + 8'd1;
                        end else begin
                            idx_p <= idx_p + 8'd1;
                        end
                    end else if (pipe1_valid || pipe2_valid) begin
                        pipe1_valid <= 1'b0;
                    end else begin
                        idx_c <= 8'd0;
                        idx_p <= 8'd0;
                        state <= ST_S1_EVAL;
                    end
                end

                ST_S1_EVAL: begin
                    total_evals <= total_evals + 16'd2;
                    begin : s1_blk
                        reg signed [23:0] n0, n1;
                        reg f0, f1;
                        reg [3:0] new_acc0, new_acc1;
                        n0 = mem_s1[0] - (mem_s1[0] >>> 3) + (acc8[0] <<< S1_SH) + get_s1_b(1'b0) + s1_rr_cur[0];
                        n1 = mem_s1[1] - (mem_s1[1] >>> 3) + (acc8[1] <<< S1_SH) + get_s1_b(1'b1) + s1_rr_cur[1];
                        f0 = (n0 >= V_TH);
                        f1 = (n1 >= V_TH);
                        mem_s1[0] <= f0 ? (n0 - V_TH) : n0;
                        mem_s1[1] <= f1 ? (n1 - V_TH) : n1;
                        new_acc0 = s1_accum_0 + {3'd0, f0};
                        new_acc1 = s1_accum_1 + {3'd0, f1};
                        s1_accum_0 <= new_acc0;
                        s1_accum_1 <= new_acc1;
                        active_spk <= active_spk + {15'd0, f0} + {15'd0, f1};

                        if (cur_t == EARLY_EXIT_T && (new_acc0 >= DTC_THRESH) && (new_acc1 == 4'd0)) begin
                            early_exit     <= 1'b1;
                            stage1_pred    <= 2'd0;
                            final_class_id <= 2'd0;
                            timesteps_exec <= cur_t + 4'd1;
                            state          <= ST_FINAL;
                        end else if (cur_t == NUM_TIMESTEPS - 1) begin
                            stage1_pred    <= 2'd1;
                            timesteps_exec <= NUM_TIMESTEPS[3:0];
                            idx_c          <= 8'd0; // grp 0..11
                            bp_idx         <= 2'd0; // bit-plane 0..2
                            mac_step       <= 9'd0; // 0..351
                            pipe1_valid    <= 1'b0;
                            pipe2_valid    <= 1'b0;
                            for (ii = 0; ii < 8; ii = ii + 1) begin
                                acc8[ii]      <= 24'sd0;
                                s2_bp_acc[ii] <= 24'sd0;
                            end
                            state <= ST_S2_L1_BP;
                        end else begin
                            cur_t   <= cur_t + 4'd1;
                            idx_c   <= 8'd0;
                            idx_p   <= 8'd0;
                            sub_cyc <= 2'd0;
                            state   <= ST_LIF1;
                        end
                    end
                end

                // Stage-2 L1: 12 groups of 8 neurons x 3 bit-planes x 352 inputs (0 multipliers!)
                ST_S2_L1_BP: begin
                    pipe2_valid <= pipe1_valid;
                    pipe2_spk   <= pipe1_spk;
                    if (pipe2_valid && pipe2_spk) begin
                        acc8[0] <= acc8[0] + {{16{rom_b0[7]}}, rom_b0};
                        acc8[1] <= acc8[1] + {{16{rom_b1[7]}}, rom_b1};
                        acc8[2] <= acc8[2] + {{16{rom_b2[7]}}, rom_b2};
                        acc8[3] <= acc8[3] + {{16{rom_b3[7]}}, rom_b3};
                        acc8[4] <= acc8[4] + {{16{rom_b4[7]}}, rom_b4};
                        acc8[5] <= acc8[5] + {{16{rom_b5[7]}}, rom_b5};
                        acc8[6] <= acc8[6] + {{16{rom_b6[7]}}, rom_b6};
                        acc8[7] <= acc8[7] + {{16{rom_b7[7]}}, rom_b7};
                    end
                    if (mac_step < 9'd352) begin
                        rom_addr    <= ADDR_S2_L1_BASE + (idx_c[3:0] * 13'd352) + {4'd0, mac_step};
                        pipe1_spk   <= spk_ssa_sum[mac_step][bp_idx];
                        pipe1_valid <= 1'b1;
                        mac_step    <= mac_step + 9'd1;
                    end else if (pipe1_valid || pipe2_valid) begin
                        pipe1_valid <= 1'b0;
                    end else begin
                        for (ii = 0; ii < 8; ii = ii + 1) begin
                            s2_bp_acc[ii] <= s2_bp_acc[ii] + (acc8[ii] <<< bp_idx);
                            acc8[ii]      <= 24'sd0;
                        end
                        mac_step    <= 9'd0;
                        pipe1_valid <= 1'b0;
                        pipe2_valid <= 1'b0;
                        if (bp_idx == 2'd2) begin
                            bp_idx <= 2'd0;
                            idx_k  <= 3'd0;
                            state  <= ST_S2_L1_ACT;
                        end else begin
                            bp_idx <= bp_idx + 2'd1;
                        end
                    end
                end

                ST_S2_L1_ACT: begin
                    begin : s2_act_blk
                        reg [6:0] n_idx;
                        reg signed [23:0] rr_norm;
                        reg signed [23:0] h_pre;
                        n_idx   = {idx_c[3:0], idx_k};
                        rr_norm = (s2_rr_cur[n_idx] <<< S2_L1_RR_SH) >>> 4;
                        h_pre   = ((s2_bp_acc[idx_k] <<< S2_L1_SH) + get_s2_l1_b(n_idx) + rr_norm) >>> 4;
                        if (h_pre <= 24'sd0)
                            h_uint8[n_idx] <= 8'd0;
                        else if (h_pre >= 24'sd255)
                            h_uint8[n_idx] <= 8'd255;
                        else
                            h_uint8[n_idx] <= h_pre[7:0];
                    end

                    if (idx_k == 3'd7) begin
                        idx_k <= 3'd0;
                        for (ii = 0; ii < 8; ii = ii + 1) s2_bp_acc[ii] <= 24'sd0;
                        if (idx_c == 8'd11) begin
                            idx_c       <= 8'd0;
                            mac_step    <= 9'd0;
                            pipe1_valid <= 1'b0;
                            pipe2_valid <= 1'b0;
                            for (ii = 0; ii < 4; ii = ii + 1) acc8[ii] <= 24'sd0;
                            state <= ST_S2_L2_MAC;
                        end else begin
                            idx_c <= idx_c + 8'd1;
                            state <= ST_S2_L1_BP;
                        end
                    end else begin
                        idx_k <= idx_k + 3'd1;
                    end
                end

                // Stage-2 L2: 96 uint8 activations -> 4 logits
                ST_S2_L2_MAC: begin
                    pipe2_valid <= pipe1_valid;
                    pipe2_u8    <= pipe1_u8;
                    if (pipe2_valid && pipe2_u8 != 8'd0) begin
                        acc8[0] <= acc8[0] + mul_u8_s8(pipe2_u8, rom_b0);
                        acc8[1] <= acc8[1] + mul_u8_s8(pipe2_u8, rom_b1);
                        acc8[2] <= acc8[2] + mul_u8_s8(pipe2_u8, rom_b2);
                        acc8[3] <= acc8[3] + mul_u8_s8(pipe2_u8, rom_b3);
                    end
                    if (mac_step < 9'd96) begin
                        rom_addr    <= ADDR_S2_L2_BASE + {4'd0, mac_step};
                        pipe1_u8    <= h_uint8[mac_step[6:0]];
                        pipe1_valid <= 1'b1;
                        mac_step    <= mac_step + 9'd1;
                        if (h_uint8[mac_step[6:0]] != 8'd0)
                            total_sops <= total_sops + 16'd4;
                    end else if (pipe1_valid || pipe2_valid) begin
                        pipe1_valid <= 1'b0;
                    end else begin
                        for (ii = 0; ii < 4; ii = ii + 1) begin
                            s2_logits[ii] <= ((acc8[ii] <<< S2_L2_SH) >>> 4) + get_s2_l2_b(ii[1:0]);
                            acc8[ii]      <= 24'sd0;
                        end
                        state <= ST_FINAL;
                    end
                end

                ST_FINAL: begin
                    if (!early_exit) begin
                        if (s2_logits[0] >= s2_logits[1] && s2_logits[0] >= s2_logits[2] && s2_logits[0] >= s2_logits[3])
                            final_class_id <= 2'd0;
                        else if (s2_logits[1] >= s2_logits[2] && s2_logits[1] >= s2_logits[3])
                            final_class_id <= 2'd1;
                        else if (s2_logits[2] >= s2_logits[3])
                            final_class_id <= 2'd2;
                        else
                            final_class_id <= 2'd3;
                    end
                    if (total_evals > 16'd0)
                        sparsity_pct <= 8'd100 - (({16'd0, active_spk} * 32'd100) / {16'd0, total_evals});
                    else
                        sparsity_pct <= 8'd80;
                    state <= ST_WRITE_OUT;
                end

                ST_WRITE_OUT: begin
                    m_axis_tvalid <= 1'b1;
                    m_axis_tlast  <= 1'b1;
                    m_axis_tdata  <= {(total_sops > 20'd65535 ? 16'hFFFF : total_sops[15:0]), sparsity_pct[7:0], timesteps_exec[3:0], stage1_pred[1:0], final_class_id[1:0]};
                    if (m_axis_tready) begin
                        state <= ST_IDLE;
                    end
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

    assign probe_in_tdata     = s_axis_tdata;
    assign probe_in_tvalid    = s_axis_tvalid;
    assign probe_in_tready    = s_axis_tready;
    assign probe_in_tlast     = s_axis_tlast;
    assign probe_out_tdata    = m_axis_tdata;
    assign probe_out_tvalid   = m_axis_tvalid;
    assign probe_out_tlast    = m_axis_tlast;
    assign probe_state        = state[2:0];
    assign probe_current_t    = timesteps_exec;
    assign probe_early_exit   = early_exit;
    assign probe_final_class  = final_class_id;
    assign probe_spikes_0     = {4'd0, s1_accum_0};
    assign probe_spikes_1     = {4'd0, s1_accum_1};
    assign probe_sops_count   = total_sops;
    assign probe_sparsity_pct = sparsity_pct;

    reg [15:0] power_mw_reg;
    reg [31:0] energy_pj_reg;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            power_mw_reg  <= 16'd1;
            energy_pj_reg <= 32'd0;
        end else begin
            case (state)
                ST_IDLE, ST_CLR_MEM: begin power_mw_reg <= 16'd4;  energy_pj_reg <= energy_pj_reg + 32'd40; end
                ST_READ_IN:          begin power_mw_reg <= 16'd12; energy_pj_reg <= energy_pj_reg + 32'd120; end
                ST_WRITE_OUT:        begin power_mw_reg <= 16'd8;  energy_pj_reg <= energy_pj_reg + 32'd80; end
                default:             begin power_mw_reg <= 16'd32; energy_pj_reg <= energy_pj_reg + 32'd320; end
            endcase
        end
    end
    assign probe_power_mw  = power_mw_reg;
    assign probe_energy_pj = energy_pj_reg;

endmodule
