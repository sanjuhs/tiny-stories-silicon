// Replay the shared interface with a coefficient store and the real existing wide dot.
module w8_wkv_v2_shared_fixture #(
    parameter bit PAIRED_FINISH = 0,
    parameter bit HOLD_ESCAPE_INPUT = 0,
    parameter bit FAST_FINISH = 1,
    parameter bit STALL_COEFFICIENTS = 0,
    parameter int FAST_OPERAND_BITS = 22,
    parameter bit REFERENCE_TRANSPORT = 0,
    parameter bit EARLY_ROW_SCHEDULING = 0,
    parameter bit GROUPED_FINAL_ADD = 0
) (
    input  logic clk,
    input  logic reset,
    input  logic config_valid,
    output logic config_ready,
    input  logic [2:0] config_vector,
    input  logic [3:0] config_column,
    input  logic signed [31:0] config_value,
    input  logic row_valid,
    output logic row_ready,
    input  logic [15:0][31:0] old_row,
    input  logic signed [31:0] row_value,
    output logic out_valid,
    input  logic out_ready,
    output logic [15:0][31:0] new_row,
    output logic signed [31:0] projection,
    output logic fallback_product_group
);
    logic [31:0] coefficients [0:4][0:15];
    logic coefficient_need, coefficient_valid;
    logic [2:0] coefficient_plane;
    logic [1:0] coefficient_quarter;
    logic [3:0][31:0] coefficient_words;
    logic [2:0] read_plane;
    logic [1:0] read_quarter;
    logic wide_request, wide_request_ready, wide_response_valid, wide_response_ready;
    logic signed [31:0] wide_left, wide_right;
    logic signed [67:0] wide_response;
    logic signed [31:0] raw_projection;
    if (REFERENCE_TRANSPORT) begin : projection_boundary
        w8_q16_transport transport (.value(raw_projection), .transported(projection));
    end else assign projection = raw_projection;
    always_ff @(posedge clk)
        if (config_valid && config_ready && config_vector < 5)
            coefficients[config_vector][config_column] <= config_value;
    for (genvar lane = 0; lane < 4; lane++) begin : coeff_lane
        assign coefficient_words[lane] = coefficients[read_plane][{read_quarter, 2'(lane)}];
    end

    if (STALL_COEFFICIENTS) begin : delayed_coefficients
        logic pending;
        logic [1:0] next_delay;
        logic [2:0] remaining;
        assign coefficient_valid = !reset && pending && remaining == 0;
        always_ff @(posedge clk) begin
            if (reset) begin
                pending <= 0;
                next_delay <= 0;
            end else if (pending) begin
                if (remaining != 0) remaining <= remaining - 1'b1;
                else if (coefficient_need) pending <= 0;
            end else if (coefficient_need) begin
                pending <= 1;
                read_plane <= coefficient_plane;
                read_quarter <= coefficient_quarter;
                remaining <= {1'b0, next_delay} + 3'd1;
                next_delay <= next_delay + 1'b1;
            end
        end
`ifdef W8_WKV_PROTOCOL_CHECKS
        always_ff @(posedge clk)
            if (!reset && pending && (!coefficient_need || read_plane !== coefficient_plane ||
                                     read_quarter !== coefficient_quarter))
                $fatal(1, "The WKV coefficient request changed before the response");
`endif
    end else begin : immediate_coefficients
        assign coefficient_valid = coefficient_need;
        assign read_plane = coefficient_plane;
        assign read_quarter = coefficient_quarter;
    end

    w8_wkv_v2_rows #(.CACHE_COEFFICIENTS(0), .FAST_FINISH(FAST_FINISH), .EARLY_BURST(1),
                     .COEFFICIENT_QUARTET(1), .EXTERNAL_ESCAPE(1), .PAIRED_FINISH(PAIRED_FINISH),
                     .HOLD_ESCAPE_INPUT(HOLD_ESCAPE_INPUT), .FAST_OPERAND_BITS(FAST_OPERAND_BITS),
                     .EARLY_ROW_SCHEDULING(EARLY_ROW_SCHEDULING), .GROUPED_FINAL_ADD(GROUPED_FINAL_ADD)) row_core (
        .clk, .reset, .config_valid, .config_ready, .config_vector, .config_column, .config_value,
        .stable_coefficients('0), .coefficient_need, .coefficient_plane, .coefficient_quarter,
        .coefficient_valid, .coefficient_words, .row_valid, .row_ready, .old_row,
        .row_value, .out_valid, .out_ready, .new_row, .projection(raw_projection), .fallback_product_group,
        .wide_request, .wide_request_ready, .wide_left, .wide_right, .wide_response_valid,
        .wide_response_ready, .wide_response,
        .matrix_active(1'b0), .matrix_valid(1'b0), .matrix_ready(), .matrix_last(1'b0),
        .matrix_activation('0), .matrix_weight('0), .matrix_products_valid(),
        .matrix_products_last(), .matrix_products()
    );
    w8_wide_projection_dot shared_full_width (
        .clk, .reset, .operand_valid(wide_request), .operand_ready(wide_request_ready), .operand_last(1'b1),
        .left(wide_left), .right(wide_right), .result_valid(wide_response_valid),
        .result_ready(wide_response_ready), .result(wide_response)
    );
endmodule
