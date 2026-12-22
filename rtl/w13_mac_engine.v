`default_nettype none

// Eight independent rows share one activation vector. The least significant
// nibble or byte pairs with activation 0. INT8 uses only activations 0..3.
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

    // Clear flushes both the pending dot and the current input.
    reg signed [23:0] stage1_inc [0:7];
    reg stage1_en;
    always @(posedge clk or negedge rst_n)
        if (!rst_n) stage1_en <= 1'b0;
        else        stage1_en <= en && !clear_acc;

    genvar lane;
    generate
        for (lane = 0; lane < 8; lane = lane + 1) begin : gen_lane
            wire signed [23:0] current = acc_out[24*lane +: 24];
            always @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    stage1_inc[lane] <= 0;
                    acc_out[24*lane +: 24] <= 0;
                end else begin
                    stage1_inc[lane] <= dot(rom_words[32*lane +: 32], act_vec, mode_int8);
                    if (clear_acc)
                        acc_out[24*lane +: 24] <= 0;
                    else if (stage1_en)
                        acc_out[24*lane +: 24] <= current + stage1_inc[lane];
                end
            end
        end
    endgenerate

    // Scale samples the pre-edge accumulator, even on a clear cycle.
    // Preserve the original lane-7 fallback on unknown selectors in simulation.
    reg signed [23:0] sel_acc;
    always @(*) begin
        case (scale_lane_sel)
            0, 1, 2, 3, 4, 5, 6: sel_acc = acc_out[24*scale_lane_sel +: 24];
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
