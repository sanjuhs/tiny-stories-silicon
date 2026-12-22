# W13 study placements, in micrometres unless the name ends in _nm.
# The first slot follows database order except when a tiled path identifies
# its strip and bank. The standalone export enumerates all slot positions.
proc origin_nm {variant kind index {name ""}} {
    if {$variant ni {baseline tiled v2}} {error "unknown variant"}
    set v2 [expr {$variant eq "v2"}]
    if {$kind eq "rom"} {
        set col [expr {$index % 9}]
        set row [expr {$index / 9}]
        if {$variant eq "tiled"} {
            if {[regexp {gen_strip\[([0-9]+)\].*gen_bank\[([0-9]+)\]} $name -> ch b]} {
                set row $ch
                set col $b
            }
        }
        set x [expr {$v2 ? 180 + 280*$col : 150 + 290*$col}]
        set y [expr {$v2 ? 260 + 560*$row : 70 + 335*$row}]
    } elseif {$kind eq "sram"} {
        set x [expr {$v2 ? 460 + 840*$index : 200 + 1060*$index}]
        set y [expr {$v2 ? 2620 : 3100}]
    } else {
        error "unknown memory kind"
    }
    return [list [expr {round($x/0.46)*460}] [expr {round($y/2.72)*2720}]]
}

# Reusable OpenROAD helper for a linked design with 1,000 DBU per micrometre.
# Supply the appropriate OpenDB instances in their original iteration order.
proc place_w13 {variant rom_instances sram_instances} {
    foreach kind {rom sram} instances [list $rom_instances $sram_instances] {
        set i 0
        foreach inst $instances {
            $inst setOrient R0
            $inst setOrigin {*}[origin_nm $variant $kind $i [$inst getName]]
            $inst setPlacementStatus FIRM
            incr i
        }
    }
    set halo [expr {$variant eq "v2" ? 10 : 16}]
    cut_rows -halo_width_x $halo -halo_width_y $halo
}

if {[info script] eq $argv0} {
    puts "design,kind,slot,x_nm,y_nm"
    foreach variant {baseline tiled v2} {
        foreach kind {rom sram} count [list [expr {$variant eq "v2" ? 36 : 72}] 3] {
            for {set i 0} {$i < $count} {incr i} {
                lassign [origin_nm $variant $kind $i] x y
                puts "$variant,$kind,$i,$x,$y"
            }
        }
    }
}
