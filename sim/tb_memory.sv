// With W13_TAGS, every active ROM word identifies its bank and word address.
module tb_memory;
    reg clk = 0, rst_n = 0, req_valid = 0;
    reg [7:0] req_ch_mask = 8'hff;
    reg [3:0] req_bank_sel;
    reg [11:0] req_addr;
    wire req_ready, rsp_valid, alt_ready, alt_valid, tiled_ready, tiled_valid;
    wire [255:0] rsp_data, alt_data;
    wire [191:0] sums;
    wire [14:0] scalar;
    reg mac_clear = 0, mac_en = 0;
    w13_rom_fabric base(.*);
    w13_v2_pingpong_fabric alt(.req_ready(alt_ready), .rsp_valid(alt_valid), .rsp_data(alt_data), .*);
    w13_tiled_rom_mac_fabric tiled(
        .req_ready(tiled_ready), .rsp_valid(tiled_valid), .rsp_ch0_scalar(scalar),
        .mac_mode_int8(1'b1), .act_vec(64'h10000), .acc_out(sums),
        .scale_en(1'b0), .scale_lane_sel(3'b0), .scale_mantissa(15'b0),
        .scale_shift(5'b0), .scaled_q11_out(), .*);

    reg por_inhibit = 0, access = 0, req_we;
    reg [3:0] req_wstrb;
    reg [31:0] req_wdata;
    wire s_valid, v2_valid;
    wire [31:0] s_data, v2_data;
    w13_sram_bridge state1(.req_valid(access), .rsp_valid(s_valid), .rsp_rdata(s_data), .*);
    w13_v2_sram_bridge state2(.req_valid(access), .rsp_valid(v2_valid), .rsp_rdata(v2_data), .*);

    task tick;
        #1 clk = 1;
        #1 clk = 0;
    endtask

    task automatic check_rom(input [3:0] sel, input [11:0] addr);
        reg [7:0] bank;
        reg [15:0] offset;
        reg [255:0] baseline_words, v2_words;
        req_bank_sel = sel;
        req_addr = addr;
        req_valid = 1;
        if (!(req_ready && alt_ready && tiled_ready)) $fatal(1, "ROM not ready");
        tick();
        if (req_ready || alt_ready || tiled_ready) $fatal(1, "Missing same-parity stall");
        req_valid = 0;
        tick();
        if (!(rsp_valid && alt_valid && tiled_valid) || scalar !== addr)
            $fatal(1, "ROM response or scalar mismatch");
        baseline_words = rsp_data;
        v2_words = alt_data;
        // The third byte of each INT8 word is the bank index. Select just
        // that byte with the activation vector to observe the local mux.
        mac_en = 1;
        tick();
        mac_en = 0;
        tick();
        for (int lane = 0; lane < 8; lane++) begin
            bank = lane*9 + sel;
            if (baseline_words[32*lane +: 32] !== {8'ha5, bank, 4'b0, addr} ||
                sums[24*lane +: 24] !== bank) $fatal(1, "Baseline/tiled bank %0d", bank);
            bank = (sel == 8 ? 32 + (lane%2)*2 : lane*4 + (sel/4)*2) + addr%2;
            offset = (sel%4)*2048 + addr/2;
            if (v2_words[32*lane +: 32] !== {8'ha5, bank, offset})
                $fatal(1, "V2 bank %0d", bank);
        end
        mac_clear = 1;
        tick();
        mac_clear = 0;
    endtask

    task automatic state_access(input [11:0] address, input [3:0] mask, input [31:0] word);
        req_addr = address;
        req_we = mask != 0;
        req_wstrb = mask;
        req_wdata = word;
        access = 1;
        tick();
        access = 0;
        if (v2_valid || s_valid !== !req_we || (!req_we && s_data !== word))
            $fatal(1, "Baseline SRAM or V2 latency at %h", address);
        tick();
        if (s_valid || v2_valid !== !req_we || (!req_we && v2_data !== word))
            $fatal(1, "V2 SRAM or baseline latency at %h", address);
    endtask

    initial begin
        tick();
        rst_n = 1;
        for (int sel = 0; sel <= 8; sel++) begin
            check_rom(sel, 12'h000);
            check_rom(sel, 12'hfff);
        end
        req_valid = 1;
        req_bank_sel = 0;
        req_addr = 0;
        tick();
        req_addr = 1;
        #1 if (!alt_ready) $fatal(1, "Opposite parity stalled");
        tick();
        if (!alt_valid || alt_data[31:0] !== 32'ha5000000) $fatal(1, "Even response");
        req_valid = 0;
        tick();
        if (!alt_valid || alt_data[31:0] !== 32'ha5010000) $fatal(1, "Odd response");

        por_inhibit = 1;
        state_access(0, 4'hf, 32'hffffffff);
        por_inhibit = 0;
        state_access(0, 0, 0);
        state_access(0, 4'hf, 32'h11223344);
        state_access(1024, 4'hf, 32'h55555555);
        state_access(2048, 4'hf, 32'h77777777);
        state_access(0, 4'h5, 32'haabbccdd);
        state_access(2048, 0, 32'h77777777);
        state_access(1024, 0, 32'h55555555);
        state_access(0, 0, 32'h11bb33dd);
        $display("PASS tagged ROMs, local lanes, V2 parity, SRAM masking, reset inhibition and read latency");
        $finish;
    end
endmodule
