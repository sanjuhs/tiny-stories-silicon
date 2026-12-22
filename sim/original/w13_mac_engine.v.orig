`default_nettype none

// Bit-Exact Striped INT4/INT8 64-MAC Engine + Mantissa/Shift Row-Scale Stage
// Matches w13_int_ref.py (`matvec_int4` + `rshift_round`) to 0-LSB!
//   - Pipeline stage 1: 8 lanes x 8 INT4 (or 4 INT8) MACs -> registered partial sums (shortens critical path!)
//   - Pipeline stage 2: 24-bit signed lane accumulators
//   - Shared mantissa+shift row dequantizer: y_q11 = ((acc * scale_m) + round) >>> shift
module w13_mac_engine (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               clear_acc,
    input  wire               en,
    input  wire               mode_int8,       // 0 = INT4 (8 w/lane), 1 = INT8 (4 w/lane)
    input  wire [255:0]       rom_words,       // 8 x 32-bit ROM words
    input  wire [63:0]        act_vec,         // 8 x signed INT8 activations
    // Bit-exact mantissa+shift row-scale port (shared across lanes)
    input  wire               scale_en,
    input  wire [2:0]         scale_lane_sel,
    input  wire [14:0]        scale_mantissa,  // uint15 in [0..32767]
    input  wire [4:0]         scale_shift,     // right shift 0..28 (mat_sh - act_sh)
    output reg  [191:0]       acc_out,         // 8 x signed 24-bit accumulators
    output reg  signed [31:0] scaled_q11_out   // bit-exact Q20.11 scaled row output
);
    wire signed [7:0] a0 = act_vec[ 7: 0];
    wire signed [7:0] a1 = act_vec[15: 8];
    wire signed [7:0] a2 = act_vec[23:16];
    wire signed [7:0] a3 = act_vec[31:24];
    wire signed [7:0] a4 = act_vec[39:32];
    wire signed [7:0] a5 = act_vec[47:40];
    wire signed [7:0] a6 = act_vec[55:48];
    wire signed [7:0] a7 = act_vec[63:56];

    // Registered stage-1 partial dot products for clean 30 MHz SS timing closure
    reg signed [23:0] stage1_inc [0:7];
    reg               stage1_en;

    genvar lane;
    generate
        for (lane = 0; lane < 8; lane = lane + 1) begin : gen_lane
            wire [31:0] w = rom_words[lane*32 +: 32];

            wire signed [3:0] w4_0 = w[ 3: 0];
            wire signed [3:0] w4_1 = w[ 7: 4];
            wire signed [3:0] w4_2 = w[11: 8];
            wire signed [3:0] w4_3 = w[15:12];
            wire signed [3:0] w4_4 = w[19:16];
            wire signed [3:0] w4_5 = w[23:20];
            wire signed [3:0] w4_6 = w[27:24];
            wire signed [3:0] w4_7 = w[31:28];

            wire signed [7:0] w8_0 = w[ 7: 0];
            wire signed [7:0] w8_1 = w[15: 8];
            wire signed [7:0] w8_2 = w[23:16];
            wire signed [7:0] w8_3 = w[31:24];

            wire signed [15:0] dot_int4 =
                (w4_0 * a0) + (w4_1 * a1) + (w4_2 * a2) + (w4_3 * a3) +
                (w4_4 * a4) + (w4_5 * a5) + (w4_6 * a6) + (w4_7 * a7);

            wire signed [17:0] dot_int8 =
                (w8_0 * a0) + (w8_1 * a1) + (w8_2 * a2) + (w8_3 * a3);

            wire signed [23:0] lane_inc = mode_int8
                ? {{6{dot_int8[17]}}, dot_int8}
                : {{8{dot_int4[15]}}, dot_int4};

            wire signed [23:0] cur_acc = acc_out[lane*24 +: 24];

            always @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    stage1_inc[lane]       <= 24'sd0;
                    acc_out[lane*24 +: 24] <= 24'sd0;
                end else begin
                    stage1_inc[lane] <= lane_inc;
                    if (clear_acc)
                        acc_out[lane*24 +: 24] <= 24'sd0;
                    else if (stage1_en)
                        acc_out[lane*24 +: 24] <= cur_acc + stage1_inc[lane];
                end
            end
        end
    endgenerate

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            stage1_en <= 1'b0;
        else
            stage1_en <= en && !clear_acc;
    end

    // Shared bit-exact mantissa+shift dequantizer (matches w13_int_ref.rshift_round)
    reg signed [23:0] sel_acc;
    always @(*) begin
        case (scale_lane_sel)
            3'd0: sel_acc = acc_out[ 23:  0];
            3'd1: sel_acc = acc_out[ 47: 24];
            3'd2: sel_acc = acc_out[ 71: 48];
            3'd3: sel_acc = acc_out[ 95: 72];
            3'd4: sel_acc = acc_out[119: 96];
            3'd5: sel_acc = acc_out[143:120];
            3'd6: sel_acc = acc_out[167:144];
            default: sel_acc = acc_out[191:168];
        endcase
    end

    wire signed [39:0] prod_40  = sel_acc * $signed({1'b0, scale_mantissa});
    wire signed [39:0] round_40 = (scale_shift == 5'd0) ? 40'sd0 : (40'sd1 <<< (scale_shift - 5'd1));
    wire signed [39:0] shifted  = (prod_40 + round_40) >>> scale_shift;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            scaled_q11_out <= 32'sd0;
        else if (scale_en)
            scaled_q11_out <= shifted[31:0];
    end
endmodule

`default_nettype wire
