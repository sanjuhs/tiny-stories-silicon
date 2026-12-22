# Run in Vivado after staging Digilent's mig.prj with fetch_mig.py.
set src [file dirname [file normalize [info script]]]
set out [file join $src build]
set preset [file join $out mig.prj]
if {![file isfile $preset]} {error "Run python3 fetch_mig.py first"}
create_project -force arty_ddr3 [file join $out project] -part xc7a100tcsg324-1
set_property target_language Verilog [current_project]
set mig design_1_mig_7series_0_0
create_ip -name mig_7series -vendor xilinx.com -library ip -module_name $mig
set_property CONFIG.XML_INPUT_FILE $preset [get_ips $mig]
generate_target all [get_ips $mig]
add_files [list [file join $src memory_sweep.v] [file join $src arty_ddr3.v]]
add_files -fileset constrs_1 [file join $src arty_ddr3.xdc]
set_property top arty_ddr3 [current_fileset]
update_compile_order -fileset sources_1

launch_runs synth_1 -jobs 4
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} {error "Synthesis failed"}
launch_runs impl_1 -to_step route_design -jobs 4
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} {error "Implementation failed"}
open_run impl_1
report_utilization -file [file join $out utilization.rpt]
report_route_status -file [file join $out route.rpt]
report_drc -file [file join $out drc.rpt]
report_timing_summary -report_unconstrained -file [file join $out timing.rpt]
foreach kind {max min} {
    set path [get_timing_paths -delay_type $kind -max_paths 1]
    if {![llength $path] || [get_property SLACK $path] < 0} {
        error "Missing or failing $kind path. Check timing.rpt."
    }
}
write_bitstream -force [file join $out arty_ddr3.bit]
