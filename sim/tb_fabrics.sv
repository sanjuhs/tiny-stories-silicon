// Side-by-side trained matrix test. Use sim/check_fabrics.py to prepare the inputs.
module tb_fabrics;
    reg clk = 0, rst_n = 0, req_valid = 0;
    reg [7:0] req_ch_mask;
    reg [3:0] req_bank_sel;
    reg [11:0] req_addr;
    wire req_ready, rsp_valid, v_ready, v_valid, t_ready, t_valid;
    wire [255:0] rsp_data, v_data;
    wire [14:0] scalar;
    reg clear_acc = 0, en = 0, mode_int8, scale_en = 0, head;
    reg [63:0] act_vec, stimulus [0:159];
    reg [2:0] scale_lane_sel;
    reg [4:0] scale_shift;
    reg [14:0] mant;
    reg [23:0] expected_acc;
    reg [31:0] expected_score;
    wire [191:0] acc_out, t_acc, v_acc;
    wire [31:0] scaled_q11_out, t_score, v_score;

    w13_rom_fabric baseline(.*);
    w13_mac_engine mac(.rom_words(rsp_data),
        .scale_mantissa(head ? rsp_data[14:0] : mant), .*);
    w13_tiled_rom_mac_fabric tiled(
        .req_ready(t_ready), .rsp_valid(t_valid), .rsp_ch0_scalar(scalar),
        .mac_clear(clear_acc), .mac_en(en), .mac_mode_int8(mode_int8),
        .scale_mantissa(head ? scalar : mant), .acc_out(t_acc), .scaled_q11_out(t_score), .*);
    w13_v2_pingpong_fabric v2(.req_ready(v_ready), .rsp_valid(v_valid), .rsp_data(v_data), .*);
    w13_v2_mac_engine v2_mac(.rom_words(v_data), .acc_out(v_acc), .scaled_q11_out(v_score),
        .scale_mantissa(head ? v_data[14:0] : mant), .*);

    task tick;
        #1 clk = 1;
        #1 clk = 0;
    endtask

    // One request every two clocks. On the next launch the MAC consumes
    // the previous response. V2 runs at the common cadence in this test.
    task automatic read_word(input integer address);
        req_ch_mask = address[15] ? 8'h01 : 8'hff;
        req_bank_sel = address[15:12];
        req_addr = address[11:0];
        req_valid = 1;
        #1;
        if ({req_ready, t_ready, v_ready} !== 3'b111) $fatal(1, "Stall at %d", address);
        tick();
        req_valid = 0;
        en = 0;
        tick();
        if ({rsp_valid, t_valid, v_valid} !== 3'b111 || scalar !== rsp_data[14:0])
            $fatal(1, "Response at %d", address);
        if (!address[15] && v_data !== rsp_data) $fatal(1, "V2 word at %d", address);
    endtask

    integer fd, rows, beats, weight_addr = 0, checked = 0, bos_rows = 0;
    initial begin
        fd = $fopen("vectors.txt", "r");
        if (!fd) $fatal(1, "Missing vectors");
        tick();
        rst_n = 1;
        for (int m = 0; m < 17; m++) begin
            if ($fscanf(fd, "%d %d %d %d %d", mode_int8, rows, beats, scale_shift, head) != 5)
                $fatal(1, "Matrix header %d", m);
            for (int j = 0; j < beats; j++)
                if ($fscanf(fd, "%h", stimulus[j]) != 1) $fatal(1, "Activation %d", j);

            for (int r = 0; r < rows; r += 8) begin
                clear_acc = 1;
                tick();
                clear_acc = 0;
                for (int j = 0; j < beats; j++) begin
                    read_word(weight_addr);
                    weight_addr++;
                    en = 1;
                    act_vec = stimulus[j];
                end
                tick();
                en = 0;
                tick();  // drain the final dot before reading the sum

                for (int k = 0; k < 8; k++) begin
                    if ($fscanf(fd, "%h %h %h", mant, expected_acc, expected_score) != 3)
                        $fatal(1, "Missing reference");
                    if (acc_out[k*24+:24] !== expected_acc || t_acc[k*24+:24] !== expected_acc ||
                        v_acc[k*24+:24] !== expected_acc)
                        $fatal(1, "Accumulator mismatch in matrix %d row %d", m, r+k);
                    if (head) begin
                        read_word(32768 + r + k);
                        if (scalar !== mant || v_data[14:0] !== mant)
                            $fatal(1, "Head scale %d", r+k);
                        bos_rows++;
                    end
                    scale_lane_sel = k[2:0];
                    scale_en = 1;
                    tick();
                    if (scaled_q11_out !== expected_score || t_score !== expected_score)
                        $fatal(1, "Baseline/tiled scale in matrix %d row %d", m, r+k);
                    scale_en = 0;
                    tick();
                    if (v_score !== expected_score) $fatal(1, "V2 scale in matrix %d row %d", m, r+k);
                    checked++;
                end
            end
        end
        $fclose(fd);
        if (weight_addr != 31872 || checked != 8704 || bos_rows != 4096)
            $fatal(1, "Incomplete matrix coverage");
        $display("PASS baseline, tiled and V2: 17 matrices, 8704 rows each including all 4096 BOS logits");
        $finish;
    end
endmodule
