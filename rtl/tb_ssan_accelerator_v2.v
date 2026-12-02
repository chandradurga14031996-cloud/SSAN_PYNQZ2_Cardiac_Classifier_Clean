`timescale 1ns / 1ps

module tb_ssan_accelerator_v2;
    reg clk = 0;
    reg rst_n = 0;

    reg [31:0] s_axis_tdata = 0;
    reg        s_axis_tvalid = 0;
    wire       s_axis_tready;
    reg        s_axis_tlast = 0;

    wire [31:0] m_axis_tdata;
    wire        m_axis_tvalid;
    reg         m_axis_tready = 1;
    wire        m_axis_tlast;

    ssan_accelerator_top #(
        .HEX_WEIGHT_FILE("ssan_weights_64.hex")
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
        .m_axis_tlast(m_axis_tlast)
    );

    always #5 clk = ~clk;

    localparam NUM_BEATS = 80;
    reg [31:0] vec_mem [0:NUM_BEATS*186 - 1];
    integer exp_fd, scan_rc;
    integer b_idx, exp_cls, exp_t, exp_sops, exp_spar;
    integer got_cls, got_t;
    integer i, matches, t_matches;
    integer cyc_start, cyc_end;
    integer cyc_cnt = 0;

    always @(posedge clk) cyc_cnt <= cyc_cnt + 1;

    initial begin
        $readmemh("xsim_test_vectors.hex", vec_mem);
        exp_fd = $fopen("xsim_expected.txt", "r");
        if (exp_fd == 0) begin
            $display("[!] Error opening xsim_expected.txt");
            $finish;
        end

        rst_n = 0;
        #50;
        rst_n = 1;
        #20;

        matches = 0;
        t_matches = 0;

        for (b_idx = 0; b_idx < NUM_BEATS; b_idx = b_idx + 1) begin
            scan_rc = $fscanf(exp_fd, "%d %d %d %d %d\n", i, exp_cls, exp_t, exp_sops, exp_spar);

            // Wait for s_axis_tready
            @(posedge clk);
            while (!s_axis_tready) @(posedge clk);
            cyc_start = cyc_cnt;

            for (i = 0; i < 186; i = i + 1) begin
                while (!s_axis_tready) @(posedge clk);
                s_axis_tdata  = vec_mem[b_idx * 186 + i];
                s_axis_tvalid = 1'b1;
                s_axis_tlast  = (i == 185) ? 1'b1 : 1'b0;
                @(posedge clk);
            end
            s_axis_tvalid = 1'b0;
            s_axis_tlast  = 1'b0;

            @(posedge clk);
            while (!m_axis_tvalid) @(posedge clk);
            cyc_end = cyc_cnt;
            got_cls = m_axis_tdata[1:0];
            got_t   = m_axis_tdata[7:4];

            if (got_cls == exp_cls) matches = matches + 1;
            if (got_t == exp_t) t_matches = t_matches + 1;

            if (got_cls != exp_cls || got_t != exp_t || b_idx < 10) begin
                $display("Beat %2d | Exp(cls=%0d, t=%0d) | RTL(cls=%0d, t=%0d, sops=%0d, spar=%0d%%) | Cycles=%0d (%0.3f ms) %s",
                         b_idx, exp_cls, exp_t, got_cls, got_t, m_axis_tdata[31:16], m_axis_tdata[15:8],
                         (cyc_end - cyc_start), (cyc_end - cyc_start) * 0.00001,
                         (got_cls == exp_cls && got_t == exp_t) ? "OK" : "MISMATCH");
            end
        end

        $fclose(exp_fd);
        $display("\n=======================================================");
        $display("  XSIM BIT-EXACT VERIFICATION SUMMARY (%0d beats)", NUM_BEATS);
        $display("  Class Matches   : %0d / %0d", matches, NUM_BEATS);
        $display("  Timestep Matches: %0d / %0d", t_matches, NUM_BEATS);
        $display("=======================================================\n");
        $finish;
    end
endmodule
