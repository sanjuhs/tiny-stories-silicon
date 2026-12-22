// Include inside a MAC module. Each variant owns its pipeline registers.
    // A part-select is unsigned in Verilog, even when its parent is signed.
    // Sign both operands before multiplying. The largest dot is 4*128*128.
    function automatic signed [23:0] dot;
        input [31:0] weights;
        input [63:0] acts;
        input int8_mode;
        integer k;
        reg signed [15:0] sum4;
        reg signed [17:0] sum8;
        begin
            sum4 = 0;
            sum8 = 0;
            for (k = 0; k < 8; k = k + 1)
                sum4 = sum4 + $signed(weights[4*k +: 4]) * $signed(acts[8*k +: 8]);
            for (k = 0; k < 4; k = k + 1)
                sum8 = sum8 + $signed(weights[8*k +: 8]) * $signed(acts[8*k +: 8]);
            dot = int8_mode ? {{6{sum8[17]}}, sum8} : {{8{sum4[15]}}, sum4};
        end
    endfunction
