// The row's last beat supplies the activation peak and decoded unsigned Q0.24
// scale. Each beat has sixteen signed activations and signed ROM weight codes.
module w14_int8_head_dot (
    input  logic clk, reset,
    input  logic operand_valid,
    output logic operand_ready,
    input  logic operand_last,
    input  logic [15:0][7:0] activation, weight,
    input  logic [31:0] peak_q16,
    input  logic [23:0] row_scale_q24,
    output logic result_valid,
    input  logic result_ready,
    output logic signed [31:0] result_q16,
    output logic saturated
);
    logic dot_valid, dot_ready;
    logic signed [23:0] queued_dot;
    logic [31:0] queued_peak;
    logic [23:0] queued_scale;

    w14_int8_head_accumulate accumulate (
        .clk, .reset, .operand_valid, .operand_ready, .operand_last,
        .activation, .weight, .operand_pair(1'b0), .activation_extra('0), .weight_extra('0),
        .peak_q16, .row_scale_q24,
        .dot_valid, .dot_ready, .queued_dot, .queued_peak, .queued_scale
    );
    w14_int8_head_scale scale (
        .clk, .reset, .dot_valid, .dot_ready, .dot(queued_dot),
        .peak_q16(queued_peak), .row_scale_q24(queued_scale),
        .result_valid, .result_ready, .result_q16, .saturated
    );
endmodule

module w14_int8_head_accumulate #(
    parameter bit PAIR_VOCABULARY = 0
) (
    input  logic clk, reset,
    input  logic operand_valid,
    output logic operand_ready,
    input  logic operand_last,
    input  logic [15:0][7:0] activation, weight,
    input  logic operand_pair,
    input  logic [15:0][7:0] activation_extra,
    input  logic [15:0][3:0] weight_extra,
    input  logic [31:0] peak_q16,
    input  logic [23:0] row_scale_q24,
    output logic dot_valid,
    input  logic dot_ready,
    output logic signed [23:0] queued_dot,
    output logic [31:0] queued_peak,
    output logic [23:0] queued_scale
);
    logic signed [15:0] products [16];
    logic signed [16:0] pairs [8];
    logic signed [17:0] quads [4];
    logic signed [18:0] halves [2];
    logic signed [19:0] beat_sum;
    logic signed [23:0] accumulator;
    logic summed_valid, summed_last, reserved;
    wire accept = operand_valid && operand_ready;
    wire dequeue = dot_valid && dot_ready;
    wire signed [23:0] extended_sum = {{4{beat_sum[19]}}, beat_sum};
    wire signed [23:0] next_dot = accumulator + extended_sum;

    // One reserved end-of-row slot lets the first beats of the next row enter
    // while the preceding dot is waiting on scaling. Final beats stay ordered.
    assign operand_ready = !reset && (!operand_last || !reserved);
    for (genvar lane = 0; lane < 16; lane++) begin : multiply
        always_ff @(posedge clk) products[lane] <= $signed(activation[lane]) * $signed(weight[lane]);
    end
    for (genvar pair = 0; pair < 8; pair++) begin : add_pair
        always_ff @(posedge clk) pairs[pair] <= 17'(products[2*pair]) + 17'(products[2*pair+1]);
    end
    for (genvar group = 0; group < 4; group++) begin : add_quad
        always_ff @(posedge clk) quads[group] <= 18'(pairs[2*group]) + 18'(pairs[2*group+1]);
    end
    for (genvar half = 0; half < 2; half++) begin : add_half
        always_ff @(posedge clk) halves[half] <= 19'(quads[2*half]) + 19'(quads[2*half+1]);
    end
    if (PAIR_VOCABULARY) begin : paired
        logic signed [11:0] extra_products [16];
        logic signed [12:0] extra_pairs [8];
        logic signed [13:0] extra_quads [4];
        logic signed [14:0] extra_halves [2];
        for (genvar lane = 0; lane < 16; lane++) begin : multiply
            always_ff @(posedge clk)
                extra_products[lane] <= operand_pair ?
                    $signed(activation_extra[lane]) * $signed(weight_extra[lane]) : 12'sd0;
        end
        for (genvar pair = 0; pair < 8; pair++) begin : add_pair
            always_ff @(posedge clk)
                extra_pairs[pair] <= 13'(extra_products[2*pair]) + 13'(extra_products[2*pair+1]);
        end
        for (genvar group = 0; group < 4; group++) begin : add_quad
            always_ff @(posedge clk)
                extra_quads[group] <= 14'(extra_pairs[2*group]) + 14'(extra_pairs[2*group+1]);
        end
        for (genvar half = 0; half < 2; half++) begin : add_half
            always_ff @(posedge clk)
                extra_halves[half] <= 15'(extra_quads[2*half]) + 15'(extra_quads[2*half+1]);
        end
        // Both trees remain full precision. Sum before the single row-scale
        // operation so grouping the products cannot change rounding.
        always_ff @(posedge clk)
            beat_sum <= (20'(halves[0]) + 20'(halves[1])) +
                        (20'(extra_halves[0]) + 20'(extra_halves[1]));
    end else begin : single
        always_ff @(posedge clk) beat_sum <= 20'(halves[0]) + 20'(halves[1]);
    end
    w8_wkv_v2_tag #(.DEPTH(5), .WIDTH(1)) track_beats (
        .clk, .reset, .in_valid(accept), .in_tag(operand_last),
        .out_valid(summed_valid), .out_tag(summed_last)
    );
    always_ff @(posedge clk) begin
        if (reset) begin
            accumulator <= '0;
            reserved <= 0;
            dot_valid <= 0;
        end else begin
            if (accept && operand_last) begin
                reserved <= 1;
                queued_peak <= peak_q16;
                queued_scale <= row_scale_q24;
            end
            if (summed_valid) begin
                accumulator <= summed_last ? 24'sd0 : next_dot;
                if (summed_last) begin
                    queued_dot <= next_dot;
                    dot_valid <= 1;
                end
            end
            if (dequeue) begin
                reserved <= 0;
                dot_valid <= 0;
            end
        end
    end
`ifndef SYNTHESIS
    always_ff @(posedge clk) if (accept && !PAIR_VOCABULARY)
        assert (!operand_pair) else $fatal(1, "Paired operand sent to a single-slice head accumulator");
`endif
endmodule
