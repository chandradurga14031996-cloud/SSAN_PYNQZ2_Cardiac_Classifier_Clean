# ==============================================================================
# VIVADO 2018.2 BATCH BITSTREAM BUILD SCRIPT FOR COMPACT HARDWARE SSAN V2
# Target Board: AMD-Xilinx PYNQ-Z2 (Zynq-7020 / xc7z020clg400-1 @ 100 MHz)
# Usage:
#   Full batch build (Intra or Inter):
#     vivado -mode batch -source vivado/build_v2_bitstream.tcl -tclargs intra
#     vivado -mode batch -source vivado/build_v2_bitstream.tcl -tclargs inter
#   Create Vivado project only (for GUI step-by-step inspection & execution):
#     vivado -mode batch -source vivado/build_v2_bitstream.tcl -tclargs intra create_only
# ==============================================================================

set tag "intra"
if {$argc > 0} {
    set tag [lindex $argv 0]
}
set create_only 0
if {$argc > 1 && [lindex $argv 1] eq "create_only"} {
    set create_only 1
}

set script_dir [file dirname [info script]]
set root_dir [file normalize [file join $script_dir ".."]]
set rtl_dir [file join $root_dir "rtl"]
set proj_dir [file join $script_dir "ssan_v2_proj_$tag"]
set design_name "ssan_pynqz2_bd"
set target_part "xc7z020clg400-1"

puts "=================================================================="
puts "  BUILDING PYNQ-Z2 V2 BITSTREAM (TAG: $tag)"
puts "=================================================================="

create_project ssan_v2_proj $proj_dir -part $target_part -force

# Add RTL, params header, and BRAM hex ROM
add_files -norecurse [file join $rtl_dir "ssan_accelerator_v23.v"]
add_files -norecurse [file join $rtl_dir "ssan_params.vh"]
add_files -norecurse [file join $rtl_dir "ssan_weights_64.hex"]
set_property include_dirs [list $rtl_dir] [current_fileset]
set_property file_type {Memory Initialization Files} [get_files [file join $rtl_dir "ssan_weights_64.hex"]]
update_compile_order -fileset sources_1

# Create Zynq-7020 + AXI DMA Block Design
create_bd_design $design_name

set ps7 [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 processing_system7_0]
set_property -dict [list \
    CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ {100} \
    CONFIG.PCW_USE_M_AXI_GP0 {1} \
    CONFIG.PCW_USE_S_AXI_HP0 {1} \
    CONFIG.PCW_EN_CLK0_PORT {1} \
    CONFIG.PCW_EN_RST0_PORT {1} \
] $ps7

set rst [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst_ps7_0_100M]
connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK0] [get_bd_pins rst_ps7_0_100M/slowest_sync_clk]
connect_bd_net [get_bd_pins processing_system7_0/FCLK_RESET0_N] [get_bd_pins rst_ps7_0_100M/ext_reset_in]

set dma [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_dma:7.1 axi_dma_0]
set_property -dict [list \
    CONFIG.c_include_sg {0} \
    CONFIG.c_sg_include_stscntrl_strm {0} \
    CONFIG.c_m_axi_mm2s_data_width {32} \
    CONFIG.c_m_axis_mm2s_tdata_width {32} \
    CONFIG.c_m_axi_s2mm_data_width {32} \
    CONFIG.c_s_axis_s2mm_tdata_width {32} \
] $dma

set periph [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 ps7_0_axi_periph]
set_property -dict [list CONFIG.NUM_MI {1}] $periph
connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK0] \
               [get_bd_pins processing_system7_0/M_AXI_GP0_ACLK] \
               [get_bd_pins ps7_0_axi_periph/ACLK] \
               [get_bd_pins ps7_0_axi_periph/S00_ACLK] \
               [get_bd_pins ps7_0_axi_periph/M00_ACLK] \
               [get_bd_pins axi_dma_0/s_axi_lite_aclk]
connect_bd_net [get_bd_pins rst_ps7_0_100M/peripheral_aresetn] \
               [get_bd_pins ps7_0_axi_periph/ARESETN] \
               [get_bd_pins ps7_0_axi_periph/S00_ARESETN] \
               [get_bd_pins ps7_0_axi_periph/M00_ARESETN] \
               [get_bd_pins axi_dma_0/axi_resetn]
connect_bd_intf_net [get_bd_intf_pins processing_system7_0/M_AXI_GP0] [get_bd_intf_pins ps7_0_axi_periph/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins ps7_0_axi_periph/M00_AXI] [get_bd_intf_pins axi_dma_0/S_AXI_LITE]

set smc [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 axi_smc]
set_property -dict [list CONFIG.NUM_SI {2}] $smc
connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK0] \
               [get_bd_pins axi_smc/aclk] \
               [get_bd_pins axi_dma_0/m_axi_mm2s_aclk] \
               [get_bd_pins axi_dma_0/m_axi_s2mm_aclk] \
               [get_bd_pins processing_system7_0/S_AXI_HP0_ACLK]
connect_bd_net [get_bd_pins rst_ps7_0_100M/peripheral_aresetn] [get_bd_pins axi_smc/aresetn]
connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXI_MM2S] [get_bd_intf_pins axi_smc/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXI_S2MM] [get_bd_intf_pins axi_smc/S01_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_smc/M00_AXI] [get_bd_intf_pins processing_system7_0/S_AXI_HP0]

set accel [create_bd_cell -type module -reference ssan_accelerator_top ssan_accelerator_top_0]
connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXIS_MM2S] [get_bd_intf_pins ssan_accelerator_top_0/s_axis]
connect_bd_intf_net [get_bd_intf_pins ssan_accelerator_top_0/m_axis] [get_bd_intf_pins axi_dma_0/S_AXIS_S2MM]
connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK0] [get_bd_pins ssan_accelerator_top_0/clk]
connect_bd_net [get_bd_pins rst_ps7_0_100M/peripheral_aresetn] [get_bd_pins ssan_accelerator_top_0/rst_n]

assign_bd_address
validate_bd_design
save_bd_design

# Generate wrapper and set top
make_wrapper -files [get_files $proj_dir/ssan_v2_proj.srcs/sources_1/bd/$design_name/$design_name.bd] -top
add_files -norecurse $proj_dir/ssan_v2_proj.srcs/sources_1/bd/$design_name/hdl/${design_name}_wrapper.v
set_property top ${design_name}_wrapper [current_fileset]
update_compile_order -fileset sources_1

# Add simulation testbench & vectors to sim_1 for one-click Vivado GUI simulation
set_property SOURCE_SET sources_1 [get_filesets sim_1]
add_files -fileset sim_1 -norecurse [file join $rtl_dir "tb_ssan_accelerator_v2.v"]
add_files -fileset sim_1 -norecurse [file join $rtl_dir "xsim_test_vectors.hex"]
add_files -fileset sim_1 -norecurse [file join $rtl_dir "xsim_expected.txt"]
set_property top tb_ssan_accelerator_v2 [get_filesets sim_1]
set_property top_lib xil_defaultlib [get_filesets sim_1]
set_property include_dirs [list $rtl_dir] [get_filesets sim_1]

# Configure timing-closure implementation strategy
set_property strategy Performance_ExplorePostRoutePhysOpt [get_runs impl_1]

if {$create_only} {
    puts "=================================================================="
    puts "  CREATED VIVADO PROJECT ONLY: $proj_dir/ssan_v2_proj.xpr"
    puts "  Open in Vivado 2018.2 GUI to run Sim / Synth / Impl / Bitstream step-by-step."
    puts "=================================================================="
    return
}

# Run Synthesis & Implementation
launch_runs synth_1 -jobs 8
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] != "100%"} {
    error "Synthesis failed!"
}

launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] != "100%"} {
    error "Implementation/Bitstream failed!"
}

# Export reports and PYNQ bit + hwh
open_run impl_1
set res_dir [file join $root_dir "results"]
set pynq_dir [file join $root_dir "pynq"]
report_utilization -file [file join $res_dir "ssan_v2_${tag}_utilization.rpt"]
report_timing_summary -file [file join $res_dir "ssan_v2_${tag}_timing.rpt"]
report_power -file [file join $res_dir "ssan_v2_${tag}_power.rpt"]

set bit_src [file join $proj_dir "ssan_v2_proj.runs" "impl_1" "${design_name}_wrapper.bit"]
set hwh_src [file join $proj_dir "ssan_v2_proj.srcs" "sources_1" "bd" $design_name "hw_handoff" "${design_name}.hwh"]

file copy -force $bit_src [file join $pynq_dir "ssan_pynqz2_v2_${tag}.bit"]
file copy -force $hwh_src [file join $pynq_dir "ssan_pynqz2_v2_${tag}.hwh"]

if {$tag eq "intra"} {
    file copy -force $bit_src [file join $pynq_dir "ssan_pynqz2_top.bit"]
    file copy -force $hwh_src [file join $pynq_dir "ssan_pynqz2_top.hwh"]
}

puts "=================================================================="
puts "  SUCCESS: Built $pynq_dir/ssan_pynqz2_v2_${tag}.bit & .hwh"
puts "=================================================================="
