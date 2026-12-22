# vivado -mode batch -source build.tcl
# Non-project flow. This only builds a volatile configuration file.
set src [file dirname [file normalize [info script]]]
cd [file join $src build]
foreach {name rows width} {weights.hex 65536 8 scales.hex 4096 4} {
    set fp [open $name r]
    set count 0
    while {[gets $fp line] >= 0} {
        if {[string length $line] != $width || ![string is xdigit -strict $line]} {
            error "Malformed $name after $count rows"
        }
        incr count
    }
    close $fp
    if {$count != $rows} {error "Wrong size for $name"}
}
set mode [lindex $argv 0]
if {$mode eq ""} {set mode uart}
set files {vocab_head.v story_packet.v}
switch -- $mode {
    uart {
        set top arty_top
        lappend files uart.v arty_top.v
        set constraints {arty100.xdc}
        set out arty_w13
    }
    spi - i2c {
        set top arty_$mode
        lappend files spi_link.v i2c_link.v arty_pmod.v
        set constraints [list pmod.xdc $mode.xdc]
        set out arty_w13_$mode
    }
    default {error "Select uart, spi or i2c"}
}
foreach f $files {read_verilog [file join $src $f]}
foreach f $constraints {read_xdc [file join $src $f]}
synth_design -top $top -part xc7a100tcsg324-1
if {[llength [get_cells -hier -filter {REF_NAME =~ RAMB*}]] == 0} {
    error "No block RAM inferred. Verify that both ROM images were loaded."
}
report_utilization -file synthesis.rpt
opt_design
place_design
phys_opt_design
route_design
report_utilization -file utilization.rpt
report_route_status -file route.rpt
report_timing_summary -report_unconstrained -file timing.rpt
report_drc -file drc.rpt
foreach kind {max min} {
    set path [get_timing_paths -delay_type $kind -max_paths 1]
    if {[llength $path] == 0 || [get_property SLACK $path] < 0} {
        error "Missing or failing $kind timing. Inspect timing.rpt."
    }
}
write_bitstream -force $out.bit
