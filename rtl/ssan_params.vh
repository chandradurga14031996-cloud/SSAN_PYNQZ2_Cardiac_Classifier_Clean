// Auto-generated V2.3 hardware parameters for CompactHardwareSSAN
localparam [3:0] C1_SH       = 4'd3;
localparam [3:0] C2_SH       = 4'd2;
localparam [3:0] Q_SH        = 4'd2;
localparam [3:0] K_SH        = 4'd2;
localparam [3:0] V_SH        = 4'd2;
localparam [3:0] S1_SH       = 4'd0;
localparam [3:0] S1_RR_SH    = 4'd1;
localparam [3:0] S2_L1_SH    = 4'd0;
localparam [3:0] S2_L1_RR_SH = 4'd1;
localparam [3:0] S2_L2_SH    = 4'd1;
localparam [3:0] DTC_THRESH  = 4'd2;

function signed [7:0] get_c1_w;
    input [6:0] idx;
    begin
        case (idx)
            7'd0: get_c1_w = 8'sd20;
            7'd1: get_c1_w = -8'sd10;
            7'd2: get_c1_w = -8'sd13;
            7'd3: get_c1_w = 8'sd3;
            7'd4: get_c1_w = -8'sd20;
            7'd5: get_c1_w = 8'sd9;
            7'd6: get_c1_w = 8'sd17;
            7'd7: get_c1_w = -8'sd11;
            7'd8: get_c1_w = 8'sd1;
            7'd9: get_c1_w = 8'sd14;
            7'd10: get_c1_w = -8'sd102;
            7'd11: get_c1_w = 8'sd36;
            7'd12: get_c1_w = 8'sd55;
            7'd13: get_c1_w = 8'sd36;
            7'd14: get_c1_w = -8'sd31;
            7'd15: get_c1_w = -8'sd4;
            7'd16: get_c1_w = -8'sd3;
            7'd17: get_c1_w = -8'sd9;
            7'd18: get_c1_w = -8'sd7;
            7'd19: get_c1_w = -8'sd5;
            7'd20: get_c1_w = 8'sd3;
            7'd21: get_c1_w = -8'sd2;
            7'd22: get_c1_w = -8'sd20;
            7'd23: get_c1_w = 8'sd9;
            7'd24: get_c1_w = 8'sd27;
            7'd25: get_c1_w = -8'sd32;
            7'd26: get_c1_w = 8'sd14;
            7'd27: get_c1_w = -8'sd45;
            7'd28: get_c1_w = 8'sd24;
            7'd29: get_c1_w = 8'sd33;
            7'd30: get_c1_w = 8'sd5;
            7'd31: get_c1_w = 8'sd3;
            7'd32: get_c1_w = 8'sd2;
            7'd33: get_c1_w = 8'sd4;
            7'd34: get_c1_w = 8'sd2;
            7'd35: get_c1_w = -8'sd3;
            7'd36: get_c1_w = -8'sd16;
            7'd37: get_c1_w = 8'sd6;
            7'd38: get_c1_w = -8'sd5;
            7'd39: get_c1_w = -8'sd9;
            7'd40: get_c1_w = 8'sd10;
            7'd41: get_c1_w = 8'sd41;
            7'd42: get_c1_w = -8'sd23;
            7'd43: get_c1_w = -8'sd30;
            7'd44: get_c1_w = -8'sd12;
            7'd45: get_c1_w = 8'sd24;
            7'd46: get_c1_w = -8'sd10;
            7'd47: get_c1_w = 8'sd64;
            7'd48: get_c1_w = -8'sd22;
            7'd49: get_c1_w = -8'sd40;
            7'd50: get_c1_w = 8'sd7;
            7'd51: get_c1_w = -8'sd5;
            7'd52: get_c1_w = 8'sd5;
            7'd53: get_c1_w = 8'sd10;
            7'd54: get_c1_w = 8'sd5;
            7'd55: get_c1_w = -8'sd8;
            7'd56: get_c1_w = 8'sd29;
            7'd57: get_c1_w = 8'sd2;
            7'd58: get_c1_w = 8'sd10;
            7'd59: get_c1_w = 8'sd0;
            7'd60: get_c1_w = -8'sd11;
            7'd61: get_c1_w = -8'sd14;
            7'd62: get_c1_w = -8'sd8;
            7'd63: get_c1_w = 8'sd28;
            7'd64: get_c1_w = 8'sd16;
            7'd65: get_c1_w = -8'sd26;
            7'd66: get_c1_w = -8'sd4;
            7'd67: get_c1_w = -8'sd27;
            7'd68: get_c1_w = 8'sd14;
            7'd69: get_c1_w = 8'sd31;
            7'd70: get_c1_w = -8'sd4;
            7'd71: get_c1_w = -8'sd1;
            7'd72: get_c1_w = 8'sd2;
            7'd73: get_c1_w = -8'sd13;
            7'd74: get_c1_w = -8'sd5;
            7'd75: get_c1_w = 8'sd0;
            7'd76: get_c1_w = 8'sd0;
            7'd77: get_c1_w = 8'sd5;
            7'd78: get_c1_w = 8'sd11;
            7'd79: get_c1_w = 8'sd3;
            default: get_c1_w = 8'sd0;
        endcase
    end
endfunction

function signed [7:0] get_s1_rr_w;
    input [3:0] idx;
    begin
        case (idx)
            4'd0: get_s1_rr_w = 8'sd46;
            4'd1: get_s1_rr_w = -8'sd17;
            4'd2: get_s1_rr_w = -8'sd4;
            4'd3: get_s1_rr_w = -8'sd19;
            4'd4: get_s1_rr_w = 8'sd7;
            4'd5: get_s1_rr_w = -8'sd20;
            4'd6: get_s1_rr_w = -8'sd72;
            4'd7: get_s1_rr_w = -8'sd32;
            4'd8: get_s1_rr_w = 8'sd23;
            4'd9: get_s1_rr_w = -8'sd104;
            4'd10: get_s1_rr_w = 8'sd55;
            4'd11: get_s1_rr_w = -8'sd28;
            default: get_s1_rr_w = 8'sd0;
        endcase
    end
endfunction

function signed [23:0] get_b1;
    input [3:0] idx;
    begin
        case (idx)
            4'd0: get_b1 = -24'sd39;
            4'd1: get_b1 = 24'sd27;
            4'd2: get_b1 = 24'sd46;
            4'd3: get_b1 = 24'sd13;
            4'd4: get_b1 = -24'sd51;
            4'd5: get_b1 = 24'sd36;
            4'd6: get_b1 = -24'sd98;
            4'd7: get_b1 = 24'sd33;
            4'd8: get_b1 = 24'sd6;
            4'd9: get_b1 = 24'sd30;
            4'd10: get_b1 = -24'sd57;
            4'd11: get_b1 = 24'sd49;
            4'd12: get_b1 = -24'sd6;
            4'd13: get_b1 = -24'sd3;
            4'd14: get_b1 = -24'sd41;
            4'd15: get_b1 = -24'sd73;
            default: get_b1 = 24'sd0;
        endcase
    end
endfunction

function signed [23:0] get_c2_b;
    input [4:0] idx;
    begin
        case (idx)
            5'd0: get_c2_b = -24'sd43;
            5'd1: get_c2_b = -24'sd13;
            5'd2: get_c2_b = 24'sd64;
            5'd3: get_c2_b = 24'sd223;
            5'd4: get_c2_b = 24'sd3;
            5'd5: get_c2_b = 24'sd14;
            5'd6: get_c2_b = 24'sd218;
            5'd7: get_c2_b = 24'sd6;
            5'd8: get_c2_b = -24'sd156;
            5'd9: get_c2_b = 24'sd116;
            5'd10: get_c2_b = -24'sd158;
            5'd11: get_c2_b = -24'sd55;
            5'd12: get_c2_b = 24'sd83;
            5'd13: get_c2_b = -24'sd59;
            5'd14: get_c2_b = -24'sd199;
            5'd15: get_c2_b = 24'sd15;
            5'd16: get_c2_b = 24'sd78;
            5'd17: get_c2_b = -24'sd157;
            5'd18: get_c2_b = -24'sd151;
            5'd19: get_c2_b = 24'sd92;
            5'd20: get_c2_b = 24'sd25;
            5'd21: get_c2_b = -24'sd55;
            5'd22: get_c2_b = -24'sd127;
            5'd23: get_c2_b = 24'sd52;
            default: get_c2_b = 24'sd0;
        endcase
    end
endfunction

function signed [23:0] get_q_b;
    input [3:0] idx;
    begin
        case (idx)
            4'd0: get_q_b = -24'sd11;
            4'd1: get_q_b = -24'sd114;
            4'd2: get_q_b = -24'sd163;
            4'd3: get_q_b = 24'sd41;
            4'd4: get_q_b = -24'sd63;
            4'd5: get_q_b = -24'sd40;
            4'd6: get_q_b = -24'sd180;
            4'd7: get_q_b = 24'sd189;
            4'd8: get_q_b = 24'sd100;
            4'd9: get_q_b = 24'sd146;
            4'd10: get_q_b = -24'sd98;
            4'd11: get_q_b = 24'sd176;
            4'd12: get_q_b = 24'sd94;
            4'd13: get_q_b = 24'sd254;
            4'd14: get_q_b = -24'sd170;
            4'd15: get_q_b = -24'sd199;
            default: get_q_b = 24'sd0;
        endcase
    end
endfunction

function signed [23:0] get_k_b;
    input [3:0] idx;
    begin
        case (idx)
            4'd0: get_k_b = 24'sd166;
            4'd1: get_k_b = -24'sd44;
            4'd2: get_k_b = -24'sd24;
            4'd3: get_k_b = 24'sd143;
            4'd4: get_k_b = 24'sd349;
            4'd5: get_k_b = -24'sd58;
            4'd6: get_k_b = 24'sd25;
            4'd7: get_k_b = -24'sd86;
            4'd8: get_k_b = 24'sd40;
            4'd9: get_k_b = -24'sd83;
            4'd10: get_k_b = -24'sd130;
            4'd11: get_k_b = 24'sd23;
            4'd12: get_k_b = 24'sd89;
            4'd13: get_k_b = -24'sd127;
            4'd14: get_k_b = 24'sd74;
            4'd15: get_k_b = 24'sd129;
            default: get_k_b = 24'sd0;
        endcase
    end
endfunction

function signed [23:0] get_v_b;
    input [4:0] idx;
    begin
        case (idx)
            5'd0: get_v_b = 24'sd24;
            5'd1: get_v_b = 24'sd164;
            5'd2: get_v_b = 24'sd181;
            5'd3: get_v_b = -24'sd80;
            5'd4: get_v_b = 24'sd294;
            5'd5: get_v_b = -24'sd12;
            5'd6: get_v_b = 24'sd24;
            5'd7: get_v_b = -24'sd22;
            5'd8: get_v_b = -24'sd82;
            5'd9: get_v_b = -24'sd94;
            5'd10: get_v_b = -24'sd70;
            5'd11: get_v_b = 24'sd107;
            5'd12: get_v_b = 24'sd159;
            5'd13: get_v_b = 24'sd228;
            5'd14: get_v_b = -24'sd196;
            5'd15: get_v_b = -24'sd148;
            5'd16: get_v_b = 24'sd249;
            5'd17: get_v_b = -24'sd94;
            5'd18: get_v_b = 24'sd84;
            5'd19: get_v_b = 24'sd130;
            5'd20: get_v_b = -24'sd114;
            5'd21: get_v_b = 24'sd237;
            5'd22: get_v_b = -24'sd203;
            5'd23: get_v_b = 24'sd135;
            default: get_v_b = 24'sd0;
        endcase
    end
endfunction

function signed [23:0] get_ssa_b;
    input [4:0] idx;
    begin
        case (idx)
            5'd0: get_ssa_b = -24'sd9;
            5'd1: get_ssa_b = 24'sd35;
            5'd2: get_ssa_b = 24'sd5;
            5'd3: get_ssa_b = 24'sd2;
            5'd4: get_ssa_b = -24'sd69;
            5'd5: get_ssa_b = 24'sd21;
            5'd6: get_ssa_b = -24'sd13;
            5'd7: get_ssa_b = 24'sd21;
            5'd8: get_ssa_b = -24'sd7;
            5'd9: get_ssa_b = -24'sd7;
            5'd10: get_ssa_b = -24'sd24;
            5'd11: get_ssa_b = 24'sd35;
            5'd12: get_ssa_b = -24'sd15;
            5'd13: get_ssa_b = -24'sd54;
            5'd14: get_ssa_b = 24'sd11;
            5'd15: get_ssa_b = -24'sd23;
            5'd16: get_ssa_b = 24'sd22;
            5'd17: get_ssa_b = 24'sd4;
            5'd18: get_ssa_b = 24'sd14;
            5'd19: get_ssa_b = 24'sd11;
            5'd20: get_ssa_b = -24'sd6;
            5'd21: get_ssa_b = -24'sd76;
            5'd22: get_ssa_b = 24'sd0;
            5'd23: get_ssa_b = 24'sd14;
            default: get_ssa_b = 24'sd0;
        endcase
    end
endfunction

function signed [23:0] get_s1_b;
    input [0:0] idx;
    begin
        case (idx)
            1'd0: get_s1_b = -24'sd5;
            1'd1: get_s1_b = 24'sd65;
            default: get_s1_b = 24'sd0;
        endcase
    end
endfunction

function signed [23:0] get_s2_l1_b;
    input [6:0] idx;
    begin
        case (idx)
            7'd0: get_s2_l1_b = -24'sd1033;
            7'd1: get_s2_l1_b = 24'sd727;
            7'd2: get_s2_l1_b = 24'sd743;
            7'd3: get_s2_l1_b = 24'sd363;
            7'd4: get_s2_l1_b = -24'sd135;
            7'd5: get_s2_l1_b = -24'sd863;
            7'd6: get_s2_l1_b = -24'sd129;
            7'd7: get_s2_l1_b = -24'sd579;
            7'd8: get_s2_l1_b = -24'sd806;
            7'd9: get_s2_l1_b = 24'sd74;
            7'd10: get_s2_l1_b = -24'sd425;
            7'd11: get_s2_l1_b = -24'sd47;
            7'd12: get_s2_l1_b = -24'sd797;
            7'd13: get_s2_l1_b = -24'sd1055;
            7'd14: get_s2_l1_b = -24'sd346;
            7'd15: get_s2_l1_b = -24'sd686;
            7'd16: get_s2_l1_b = -24'sd876;
            7'd17: get_s2_l1_b = -24'sd468;
            7'd18: get_s2_l1_b = -24'sd1314;
            7'd19: get_s2_l1_b = 24'sd97;
            7'd20: get_s2_l1_b = -24'sd874;
            7'd21: get_s2_l1_b = -24'sd631;
            7'd22: get_s2_l1_b = -24'sd351;
            7'd23: get_s2_l1_b = 24'sd146;
            7'd24: get_s2_l1_b = -24'sd613;
            7'd25: get_s2_l1_b = -24'sd77;
            7'd26: get_s2_l1_b = -24'sd1255;
            7'd27: get_s2_l1_b = -24'sd37;
            7'd28: get_s2_l1_b = -24'sd128;
            7'd29: get_s2_l1_b = -24'sd588;
            7'd30: get_s2_l1_b = -24'sd340;
            7'd31: get_s2_l1_b = -24'sd304;
            7'd32: get_s2_l1_b = -24'sd843;
            7'd33: get_s2_l1_b = 24'sd299;
            7'd34: get_s2_l1_b = -24'sd87;
            7'd35: get_s2_l1_b = 24'sd541;
            7'd36: get_s2_l1_b = -24'sd70;
            7'd37: get_s2_l1_b = -24'sd390;
            7'd38: get_s2_l1_b = -24'sd650;
            7'd39: get_s2_l1_b = 24'sd383;
            7'd40: get_s2_l1_b = -24'sd313;
            7'd41: get_s2_l1_b = 24'sd157;
            7'd42: get_s2_l1_b = 24'sd24;
            7'd43: get_s2_l1_b = -24'sd611;
            7'd44: get_s2_l1_b = -24'sd874;
            7'd45: get_s2_l1_b = 24'sd256;
            7'd46: get_s2_l1_b = -24'sd96;
            7'd47: get_s2_l1_b = -24'sd797;
            7'd48: get_s2_l1_b = -24'sd1002;
            7'd49: get_s2_l1_b = 24'sd165;
            7'd50: get_s2_l1_b = -24'sd68;
            7'd51: get_s2_l1_b = -24'sd909;
            7'd52: get_s2_l1_b = -24'sd579;
            7'd53: get_s2_l1_b = 24'sd526;
            7'd54: get_s2_l1_b = -24'sd867;
            7'd55: get_s2_l1_b = -24'sd621;
            7'd56: get_s2_l1_b = 24'sd9;
            7'd57: get_s2_l1_b = -24'sd253;
            7'd58: get_s2_l1_b = 24'sd501;
            7'd59: get_s2_l1_b = 24'sd312;
            7'd60: get_s2_l1_b = 24'sd538;
            7'd61: get_s2_l1_b = -24'sd542;
            7'd62: get_s2_l1_b = -24'sd555;
            7'd63: get_s2_l1_b = -24'sd260;
            7'd64: get_s2_l1_b = -24'sd530;
            7'd65: get_s2_l1_b = -24'sd119;
            7'd66: get_s2_l1_b = -24'sd107;
            7'd67: get_s2_l1_b = 24'sd4;
            7'd68: get_s2_l1_b = -24'sd637;
            7'd69: get_s2_l1_b = -24'sd926;
            7'd70: get_s2_l1_b = 24'sd272;
            7'd71: get_s2_l1_b = -24'sd1083;
            7'd72: get_s2_l1_b = -24'sd941;
            7'd73: get_s2_l1_b = -24'sd1851;
            7'd74: get_s2_l1_b = -24'sd838;
            7'd75: get_s2_l1_b = -24'sd657;
            7'd76: get_s2_l1_b = -24'sd298;
            7'd77: get_s2_l1_b = 24'sd968;
            7'd78: get_s2_l1_b = 24'sd63;
            7'd79: get_s2_l1_b = -24'sd205;
            7'd80: get_s2_l1_b = -24'sd1079;
            7'd81: get_s2_l1_b = -24'sd376;
            7'd82: get_s2_l1_b = -24'sd672;
            7'd83: get_s2_l1_b = -24'sd450;
            7'd84: get_s2_l1_b = -24'sd796;
            7'd85: get_s2_l1_b = 24'sd540;
            7'd86: get_s2_l1_b = -24'sd356;
            7'd87: get_s2_l1_b = -24'sd916;
            7'd88: get_s2_l1_b = 24'sd227;
            7'd89: get_s2_l1_b = 24'sd535;
            7'd90: get_s2_l1_b = 24'sd559;
            7'd91: get_s2_l1_b = -24'sd594;
            7'd92: get_s2_l1_b = 24'sd260;
            7'd93: get_s2_l1_b = -24'sd1084;
            7'd94: get_s2_l1_b = -24'sd356;
            7'd95: get_s2_l1_b = -24'sd57;
            default: get_s2_l1_b = 24'sd0;
        endcase
    end
endfunction

function signed [23:0] get_s2_l2_b;
    input [1:0] idx;
    begin
        case (idx)
            2'd0: get_s2_l2_b = -24'sd16;
            2'd1: get_s2_l2_b = -24'sd2;
            2'd2: get_s2_l2_b = -24'sd36;
            2'd3: get_s2_l2_b = -24'sd30;
            default: get_s2_l2_b = 24'sd0;
        endcase
    end
endfunction

