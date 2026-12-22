# The archived timing sweep, adapted as a callable OpenROAD procedure.
# Load the appropriate Liberty views, linked netlist and SPEF for one
# process and RC corner before invoking this procedure.
proc report_w13_sweep {process rc} {
    foreach p {100.0 66.667 50.0 33.333} {
        puts "CORNER ${process}__RC_${rc} PERIOD ${p}ns"
        create_clock -name wb_clk_i -period $p [get_ports wb_clk_i]
        set_clock_uncertainty -setup 0.500 [get_clocks wb_clk_i]
        set_clock_uncertainty -hold  0.250 [get_clocks wb_clk_i]
        set_input_delay  6.0 -clock wb_clk_i [all_inputs -no_clocks]
        set_output_delay 6.0 -clock wb_clk_i [all_outputs]
        report_worst_slack -max
        report_worst_slack -min
        report_tns
    }
}
