`default_nettype none

// Operand isolation and an extra register between scaling and rounding.
module w13_v2_mac_engine (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               clear_acc,
    input  wire               en,
    input  wire               mode_int8,
    input  wire [255:0]       rom_words,
    input  wire [63:0]        act_vec,
    input  wire               scale_en,
    input  wire [2:0]         scale_lane_sel,
    input  wire [14:0]        scale_mantissa,
    input  wire [4:0]         scale_shift,
    output reg  [191:0]       acc_out,
    output reg  signed [31:0] scaled_q11_out
);
    wire [63:0] gated_act = en ? act_vec : 64'd0;

    `include "w13_dot.vh"

    reg signed [23:0] stage1_inc [0:7];
    reg               stage1_en;

    genvar lane;
    generate
        for (lane = 0; lane < 8; lane = lane + 1) begin : gen_lane
            wire [31:0] w = en ? rom_words[lane*32 +: 32] : 32'd0;

            wire signed [23:0] lane_inc = dot(w, gated_act, mode_int8);
            wire signed [23:0] cur_acc = acc_out[lane*24 +: 24];

            always @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    stage1_inc[lane]       <= 24'sd0;
                    acc_out[lane*24 +: 24] <= 24'sd0;
                end else begin
                    if (en)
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

    // 2-Stage Pipelined Bit-Exact Mantissa + Shift Dequantizer
    // Preserve the original lane-7 fallback on unknown selectors in simulation.
    reg signed [23:0] sel_acc;
    always @(*) begin
        case (scale_lane_sel)
            0, 1, 2, 3, 4, 5, 6: sel_acc = acc_out[24*scale_lane_sel +: 24];
            default: sel_acc = acc_out[191:168];
        endcase
    end
    // Pipeline Stage 1: 24b x 15b signed multiply
    reg signed [39:0] dq_prod_reg;
    reg [4:0]         dq_shift_reg;
    reg               dq_en_reg;

    wire signed [39:0] prod_40 = scale_en ? (sel_acc * $signed({1'b0, scale_mantissa})) : 40'sd0;

    // Pipeline Stage 2: rounding + arithmetic right shift
    wire signed [39:0] round_40 = (dq_shift_reg == 5'd0) ? 40'sd0 : (40'sd1 <<< (dq_shift_reg - 5'd1));
    wire signed [39:0] shifted  = (dq_prod_reg + round_40) >>> dq_shift_reg;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dq_prod_reg    <= 40'sd0;
            dq_shift_reg   <= 5'd0;
            dq_en_reg      <= 1'b0;
            scaled_q11_out <= 32'sd0;
        end else begin
            dq_en_reg <= scale_en;
            if (scale_en) begin
                dq_prod_reg  <= prod_40;
                dq_shift_reg <= scale_shift;
            end
            if (dq_en_reg)
                scaled_q11_out <= shifted[31:0];
        end
    end
endmodule

`default_nettype wire
