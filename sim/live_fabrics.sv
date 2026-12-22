// Provide one word address per lane. The three fabrics run in lockstep.
// Response valid enables the MACs, so the host supplies activations at
// response time. Each lane returns the unscaled signed accumulator.
module live_fabrics (
    input wire clk, rst_n, req_valid, clear_acc, mode_int8,
    input wire [14:0] word_addr,
    input wire [63:0] act_vec,
    output wire ready, valid, mismatch,
    output wire [255:0] sums
);
    wire [7:0] req_ch_mask = 8'hff;
    wire [3:0] req_bank_sel = {1'b0, word_addr[14:12]};
    wire [11:0] req_addr = word_addr[11:0];
    wire req_ready, rsp_valid, v_ready, v_valid, t_ready, t_valid;
    wire [255:0] rsp_data, v_data;
    wire [14:0] scalar;
    wire [191:0] acc_out, t_acc, v_acc;
    wire scale_en = 1'b0;
    wire [2:0] scale_lane_sel = 0;
    wire [14:0] scale_mantissa = 0;
    wire [4:0] scale_shift = 0;

    w13_rom_fabric baseline(.*);
    w13_mac_engine mac(.rom_words(rsp_data), .en(rsp_valid), .scaled_q11_out(), .*);
    w13_tiled_rom_mac_fabric tiled(
        .req_ready(t_ready), .rsp_valid(t_valid), .rsp_ch0_scalar(scalar),
        .mac_clear(clear_acc), .mac_en(t_valid), .mac_mode_int8(mode_int8),
        .acc_out(t_acc), .scaled_q11_out(), .*);
    w13_v2_pingpong_fabric v2(.req_ready(v_ready), .rsp_valid(v_valid), .rsp_data(v_data), .*);
    w13_v2_mac_engine v2_mac(.rom_words(v_data), .en(v_valid),
        .acc_out(v_acc), .scaled_q11_out(), .*);

    assign ready = req_ready && t_ready && v_ready;
    assign valid = rsp_valid && t_valid && v_valid;
    assign mismatch = rsp_valid != t_valid || rsp_valid != v_valid ||
                      (rsp_valid && (rsp_data != v_data || rsp_data[14:0] != scalar)) ||
                      acc_out != t_acc || acc_out != v_acc;
    for (genvar lane = 0; lane < 8; lane++) begin : extend
        assign sums[32*lane +: 32] = {{8{acc_out[24*lane+23]}}, acc_out[24*lane +: 24]};
    end
endmodule
