// Exercise both versions on the same edges. The old modules come from Git.
module tb_compare;
    reg clk = 0, rst_n, clear_acc, en, mode_int8, scale_en, acc_clr;
    reg [255:0] rom_words;
    reg [63:0] act_vec;
    reg [2:0] scale_lane_sel, op;
    reg [14:0] scale_mantissa;
    reg [4:0] scale_shift;
    reg signed [15:0] a, b, c;
    wire [191:0] acc_out, old_lanes;
    wire signed [31:0] scaled_q11_out, old_scaled, acc, old_acc;
    wire signed [15:0] y, old_y;
    wire y_nonzero, old_flag;

    w13_mac_engine mac (.*);
    old_w13_mac_engine old_mac (.acc_out(old_lanes), .scaled_q11_out(old_scaled), .*);
    w13_vector_wkv vec (.*);
    old_w13_vector_wkv old_vec (.acc(old_acc), .y(old_y), .y_nonzero(old_flag), .*);

    integer cycle, lane, seed = 1307;
    initial begin
        for (cycle = 0; cycle < 20000; cycle = cycle + 1) begin
            rst_n = cycle != 0 && cycle % 997 != 0;
            en = ($random(seed) & 3) != 0;
            clear_acc = ($random(seed) & 31) == 0;
            acc_clr = ($random(seed) & 15) == 0;
            mode_int8 = $random(seed);
            act_vec = {$random(seed), $random(seed)};
            for (lane = 0; lane < 8; lane = lane + 1)
                rom_words[32*lane +: 32] = $random(seed);
            scale_en = $random(seed);
            scale_lane_sel = cycle[2:0];
            scale_shift = cycle[7:3];
            scale_mantissa = $random(seed);
            op = $random(seed);
            a = $random(seed);
            b = $random(seed);
            c = $random(seed);

            // Minimum signed inputs, 24-bit wrap, then a simultaneous clear and scale.
            if (cycle < 300) begin
                en = 1;
                mode_int8 = cycle < 260;
                act_vec = {8{8'h80}};
                rom_words = mode_int8 ? {32{8'h80}} : {64{4'h8}};
                clear_acc = cycle == 260;
                scale_en = 1;
                scale_mantissa = 32767;
                acc_clr = 0;
                op = cycle[2:0];
                a = 16'h8000;
                b = 16'h8000;
                c = 16'h7fff;
            end
            if (cycle == 301) begin
                scale_en = 1;
                scale_lane_sel = 3'bx;
                op = 3'bx;
                en = 1;
            end
            #1 clk = 1;
            #1 clk = 0;
            if ({acc_out, scaled_q11_out} !== {old_lanes, old_scaled})
                $fatal(1, "MAC mismatch at cycle %0d", cycle);
            if ({acc, y, y_nonzero} !== {old_acc, old_y, old_flag})
                $fatal(1, "Vector mismatch at cycle %0d", cycle);
        end
        $display("PASS %0d cycles compared against original MAC and vector RTL", cycle);
    end
endmodule
