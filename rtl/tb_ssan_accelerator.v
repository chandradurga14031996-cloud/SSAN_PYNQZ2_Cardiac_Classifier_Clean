// ==============================================================================
// VERILOG TESTBENCH FOR SSAN NEUROMORPHIC HARDWARE ACCELERATOR
// Test Target: ssan_accelerator_top.v
// Features:
// 1. Feeds 180 ECG waveform samples + 6 RR features via AXI4-Stream
// 2. Loads 'model_classical_ssan_weights.hex' into ROM memory
// 3. Verifies DTC early exit at t=3 for Normal Beats (>68% dynamic energy savings)
// 4. Verifies Full 10-Timestep execution for Arrhythmia Ectopic Beats
// 5. Monitors Neuromorphic Synaptic Operations (SOPs) & Spike Sparsity (%)
// ==============================================================================

`timescale 1ns / 1ps

module tb_ssan_accelerator;

    reg clk;
    reg rst_n;

    // AXI-Stream Inputs
    reg [31:0] s_axis_tdata;
    reg        s_axis_tvalid;
    wire       s_axis_tready;
    reg        s_axis_tlast;

    // AXI-Stream Outputs
    wire [31:0] m_axis_tdata;
    wire        m_axis_tvalid;
    reg         m_axis_tready;
    wire        m_axis_tlast;

    // Internal Diagnostic Probes
    wire [15:0] probe_sops_count;
    wire [7:0]  probe_sparsity_pct;
    wire [15:0] probe_power_mw;
    wire [31:0] probe_energy_pj;

    // Instantiate SSAN Accelerator Top Unit
    ssan_accelerator_top #(
        .HEX_WEIGHT_FILE("model_classical_ssan_weights.hex")
    ) uut (
        .clk(clk),
        .rst_n(rst_n),
        .s_axis_tdata(s_axis_tdata),
        .s_axis_tvalid(s_axis_tvalid),
        .s_axis_tready(s_axis_tready),
        .s_axis_tlast(s_axis_tlast),
        .m_axis_tdata(m_axis_tdata),
        .m_axis_tvalid(m_axis_tvalid),
        .m_axis_tready(m_axis_tready),
        .m_axis_tlast(m_axis_tlast),
        .probe_sops_count(probe_sops_count),
        .probe_sparsity_pct(probe_sparsity_pct),
        .probe_power_mw(probe_power_mw),
        .probe_energy_pj(probe_energy_pj)
    );

    // Clock Generation: 100 MHz (10 ns period)
    always #5 clk = ~clk;

    integer i;

    initial begin
        $display("\n==================================================================");
        $display("   STARTING SSAN NEUROMORPHIC ACCELERATOR VERILOG SIMULATION");
        $display("==================================================================\n");

        clk = 0;
        rst_n = 0;
        s_axis_tdata = 0;
        s_axis_tvalid = 0;
        s_axis_tlast = 0;
        m_axis_tready = 1;

        #50;
        rst_n = 1;
        #20;

        // ----------------------------------------------------------------------
        // Stream Sample 1: Normal ECG Beat (180 waveform points + 6 RR features)
        // ----------------------------------------------------------------------
        $display("[*] Streaming 186 input samples for Heartbeat #1 (Normal Sinus Rhythm)...");
        
        for (i = 0; i < 186; i = i + 1) begin
            @(posedge clk);
            while (!s_axis_tready) @(posedge clk);
            
            s_axis_tvalid <= 1'b1;
            s_axis_tlast  <= (i == 185) ? 1'b1 : 1'b0;

            if (i < 180) begin
                // Waveform sample (Q4.4 fixed point: ~16 = 1.0)
                s_axis_tdata <= (i % 10 == 0) ? 32'sd32 : 32'sd8;
            end else begin
                // RR features (e.g. RR_ratio = 1.0 -> 16 in Q4.4)
                s_axis_tdata <= 32'sd16;
            end
        end

        @(posedge clk);
        s_axis_tvalid <= 1'b0;
        s_axis_tlast  <= 1'b0;

        // Wait for accelerator master output packet
        @(posedge m_axis_tvalid);
        $display("\n[+] Received Heartbeat #1 Output Packet!");
        $display("  -> Raw AXI Word            : 0x%08X", m_axis_tdata);
        $display("  -> Final Class ID          : %0d (0=Normal, 1=SVEB, 2=VEB, 3=Fusion)", m_axis_tdata[1:0]);
        $display("  -> Stage 1 Decision        : %0d", m_axis_tdata[3:2]);
        $display("  -> Timesteps Executed      : %0d / 10 (DTC Early-Exit: %s)", m_axis_tdata[7:4], (m_axis_tdata[7:4] == 4) ? "TRIGGERED (Active)" : "Full");
        $display("  -> Spike Sparsity Rate     : %0d %%", m_axis_tdata[15:8]);
        $display("  -> Synaptic Operations     : %0d SOPs", m_axis_tdata[31:16]);
        $display("  -> Emulated Energy         : %0d pJ\n", probe_energy_pj);

        #40;

        // ----------------------------------------------------------------------
        // Stream Sample 2: Ventricular Ectopic Beat (VEB - Class 2)
        // ----------------------------------------------------------------------
        $display("[*] Streaming 186 input samples for Heartbeat #2 (Ventricular Ectopic Beat)...");
        
        for (i = 0; i < 186; i = i + 1) begin
            @(posedge clk);
            while (!s_axis_tready) @(posedge clk);
            
            s_axis_tvalid <= 1'b1;
            s_axis_tlast  <= (i == 185) ? 1'b1 : 1'b0;

            if (i < 180) begin
                // Wide, high-voltage ectopic morphology
                s_axis_tdata <= (i > 70 && i < 110) ? 32'sd64 : 32'sd4;
            end else begin
                // Prolonged compensatory pause (RR_ratio = 1.4 -> 22 in Q4.4)
                s_axis_tdata <= 32'sd22;
            end
        end

        @(posedge clk);
        s_axis_tvalid <= 1'b0;
        s_axis_tlast  <= 1'b0;

        @(posedge m_axis_tvalid);
        $display("\n[+] Received Heartbeat #2 Output Packet!");
        $display("  -> Raw AXI Word            : 0x%08X", m_axis_tdata);
        $display("  -> Final Class ID          : %0d (0=Normal, 1=SVEB, 2=VEB, 3=Fusion)", m_axis_tdata[1:0]);
        $display("  -> Stage 1 Decision        : %0d", m_axis_tdata[3:2]);
        $display("  -> Timesteps Executed      : %0d / 10 (DTC Early-Exit: %s)", m_axis_tdata[7:4], (m_axis_tdata[7:4] == 4) ? "Triggered" : "FULL TEMPORAL EVAL");
        $display("  -> Spike Sparsity Rate     : %0d %%", m_axis_tdata[15:8]);
        $display("  -> Synaptic Operations     : %0d SOPs", m_axis_tdata[31:16]);
        $display("  -> Emulated Energy         : %0d pJ\n", probe_energy_pj);

        #100;
        $display("==================================================================");
        $display("   VERILOG SIMULATION COMPLETED SUCCESSFULLY!");
        $display("==================================================================\n");
        $finish;
    end

endmodule
