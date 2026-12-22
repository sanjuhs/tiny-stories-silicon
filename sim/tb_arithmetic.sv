// Independent integer scoreboard for all three MAC pipelines.
module tb_arithmetic;
    reg clk = 0, rst_n = 0, clear_acc, en, mode_int8, scale_en;
    reg [255:0] rom_words;
    reg [63:0] act_vec;
    reg [2:0] scale_lane_sel;
    reg [14:0] scale_mantissa;
    reg [4:0] scale_shift;
    wire [191:0] acc_out, v2_sums;
    wire [23:0] local_sum;
    wire [31:0] scaled_q11_out, v2_scaled;
    w13_mac_engine base(.*);
    w13_v2_mac_engine v2(.acc_out(v2_sums), .scaled_q11_out(v2_scaled), .*);
    w13_local_mac_lane tiled(.acc_out(local_sum), .rom_word(rom_words[31:0]), .*);

    task tick;
        #1 clk = 1;
        #1 clk = 0;
    endtask

    reg signed [23:0] sum [0:7];
    integer pending [0:7];
    reg [31:0] scaled = 0, delayed;
    integer cycle, seed = 1307;
    task check_mac;
        longint signed product;
        integer w, x;
        // Scaling reads the pre-edge sum. V2 returns the previous scale result.
        delayed = scaled;
        if (scale_en) begin
            product = sum[scale_lane_sel];
            product = product * $signed({1'b0, scale_mantissa});
            if (scale_shift != 0) product = product + (64'sd1 <<< (scale_shift - 1));
            scaled = product >>> scale_shift;
        end
        for (int lane = 0; lane < 8; lane++) begin
            if (clear_acc) sum[lane] = 0;
            else sum[lane] = sum[lane] + pending[lane];
            pending[lane] = 0;
            if (en && !clear_acc) begin
                for (int i = 0; i < (mode_int8 ? 4 : 8); i++) begin
                    x = $signed(act_vec[8*i +: 8]);
                    if (mode_int8) w = $signed(rom_words[32*lane + 8*i +: 8]);
                    else w = $signed(rom_words[32*lane + 4*i +: 4]);
                    pending[lane] += w*x;
                end
            end
        end
        tick();
        for (int lane = 0; lane < 8; lane++)
            if (acc_out[24*lane +: 24] !== sum[lane] || v2_sums[24*lane +: 24] !== sum[lane])
                $fatal(1, "sum mismatch at cycle %0d lane %0d", cycle, lane);
        if (local_sum !== sum[0] || scaled_q11_out !== scaled || v2_scaled !== delayed)
            $fatal(1, "tiled lane or scale mismatch at cycle %0d", cycle);
    endtask

    reg vec_en = 0, acc_clr = 0;
    reg [2:0] op;
    reg signed [15:0] a, b, c;
    wire signed [31:0] acc;
    wire signed [15:0] y;
    wire y_nonzero;
    w13_vector_wkv vec(.en(vec_en), .*);
    task automatic vector(input [2:0] code, input signed [15:0] x, z, addend, expected);
        op = code; a = x; b = z; c = addend; vec_en = 1;
        tick();
        vec_en = 0;
        tick();
        if (y !== expected || y_nonzero !== (expected != 0))
            $fatal(1, "vector operation %0d got %0d expected %0d", code, y, expected);
    endtask

    initial begin
        tick();
        rst_n = 1;
        for (int lane = 0; lane < 8; lane++) begin
            sum[lane] = 0;
            pending[lane] = 0;
        end
        for (cycle = 0; cycle < 4096; cycle++) begin
            // Repeated +65536 dots exercise 24-bit wrap before a simultaneous clear and scale.
            en = cycle < 300 || ($random(seed) & 3) != 0;
            clear_acc = cycle == 260 || (cycle >= 300 && ($random(seed) & 31) == 0);
            mode_int8 = cycle < 300 ? cycle < 260 : $random(seed);
            act_vec = cycle < 300 ? {8{8'h80}} : {$random(seed), $random(seed)};
            for (int lane = 0; lane < 8; lane++)
                rom_words[32*lane +: 32] = cycle < 300 ?
                    (mode_int8 ? 32'h80808080 : 32'h88888888) : $random(seed);
            scale_en = cycle < 300 || ($random(seed) & 1);
            scale_lane_sel = cycle[2:0];
            scale_shift = cycle[7:3];
            scale_mantissa = cycle < 300 ? 32767 : $random(seed);
            check_mac();
        end
        vector(0, -2048, 3072, 0, -3072);
        if (acc !== -32'sd6291456) $fatal(1, "full product was not accumulated");
        acc_clr = 1;
        vector(1, -2048, 3072, 3072, 0);
        if (acc !== 0) $fatal(1, "accumulator clear failed");
        acc_clr = 0;
        vector(2, -1, 0, 0, 0);
        vector(2, 32767, 0, 0, 32767);
        vector(3, -2048, 0, 0, 512);
        vector(4, -32768, 0, 0, -2048);
        vector(5, -32768, 0, 0, 16);
        vector(6, -32768, 0, 0, 9);
        vector(7, 128, 0, 0, 127);
        $display("PASS 4096 MAC cycles, both signed weight widths, scaling and all eight vector opcodes");
        $finish;
    end
endmodule
