// Three arithmetic stages with two unsigned/signed limbs and a carry-save reduction.
module w8_wkv_v2_mul22 #(
    parameter int OPERAND_BITS = 22,
    parameter bit GROUPED_FINAL_ADD = 0,
    localparam int PRODUCT_BITS = 2 * OPERAND_BITS
) (
    input logic clk,
    input logic signed [OPERAND_BITS-1:0] left,
    input logic signed [OPERAND_BITS-1:0] right,
    output logic signed [PRODUCT_BITS-1:0] product
);
    localparam int LOW_BITS = (OPERAND_BITS + 1) / 2;
    localparam int HIGH_BITS = OPERAND_BITS - LOW_BITS;
    if (OPERAND_BITS < 22 || OPERAND_BITS > 24) initial $fatal(1, "Unsupported fast operand width");
    wire [LOW_BITS-1:0] lo_a = left[LOW_BITS-1:0];
    wire [LOW_BITS-1:0] lo_b = right[LOW_BITS-1:0];
    wire signed [HIGH_BITS-1:0] hi_a = left[OPERAND_BITS-1:LOW_BITS];
    wire signed [HIGH_BITS-1:0] hi_b = right[OPERAND_BITS-1:LOW_BITS];
    logic [2*LOW_BITS-1:0] p_ll;
    logic signed [OPERAND_BITS:0] p_hl, p_lh;
    logic signed [2*HIGH_BITS-1:0] p_hh;
    logic [PRODUCT_BITS-1:0] reduced_sum, reduced_carry;
    wire [PRODUCT_BITS-1:0] a = {{(2*HIGH_BITS){1'b0}}, p_ll};
    wire [PRODUCT_BITS-1:0] b = {{(HIGH_BITS-1){p_hl[OPERAND_BITS]}}, p_hl, {LOW_BITS{1'b0}}};
    wire [PRODUCT_BITS-1:0] c = {{(HIGH_BITS-1){p_lh[OPERAND_BITS]}}, p_lh, {LOW_BITS{1'b0}}};
    wire [PRODUCT_BITS-1:0] d = {p_hh, {(2*LOW_BITS){1'b0}}};
    wire [PRODUCT_BITS-1:0] first_sum = a ^ b ^ c;
    wire [PRODUCT_BITS-1:0] first_carry = ((a & b) | (a & c) | (b & c)) << 1;
    wire [PRODUCT_BITS-1:0] final_sum;

    if (GROUPED_FINAL_ADD) begin : grouped_sum
        localparam int BLOCK_BITS = 8;
        localparam int BLOCKS = (PRODUCT_BITS + BLOCK_BITS - 1) / BLOCK_BITS;
        logic [BLOCKS:0] carry_in;
        assign carry_in[0] = 0;
        for (genvar block = 0; block < BLOCKS; ++block) begin : carry_block
            localparam int WORD_START = BLOCK_BITS * block;
            localparam int WIDTH = (block == BLOCKS - 1) ? PRODUCT_BITS - WORD_START : BLOCK_BITS;
            wire [WIDTH-1:0] left_bits = reduced_sum[WORD_START +: WIDTH];
            wire [WIDTH-1:0] right_bits = reduced_carry[WORD_START +: WIDTH];
            wire [WIDTH:0] local_sum = {1'b0, left_bits} + {1'b0, right_bits};
            wire propagate = &(left_bits | right_bits);
            // Each short sum is formed in parallel. A carry can skip any
            // block whose bit pairs would individually transmit it.
            assign carry_in[block+1] = local_sum[WIDTH] || (propagate && carry_in[block]);
            assign final_sum[WORD_START +: WIDTH] = local_sum[WIDTH-1:0] + WIDTH'(carry_in[block]);
        end
    end else assign final_sum = reduced_sum + reduced_carry;

    always_ff @(posedge clk) begin
        p_ll <= lo_a * lo_b;
        p_hl <= hi_a * $signed({1'b0, lo_b});
        p_lh <= $signed({1'b0, lo_a}) * hi_b;
        p_hh <= hi_a * hi_b;
        reduced_sum <= first_sum ^ first_carry ^ d;
        reduced_carry <= ((first_sum & first_carry) | (first_sum & d) | (first_carry & d)) << 1;
        product <= final_sum;
    end
endmodule

module w8_wkv_v2_tag #(
    parameter int DEPTH = 3,
    parameter int WIDTH = 5
) (
    input logic clk,
    input logic reset,
    input logic in_valid,
    input logic [WIDTH-1:0] in_tag,
    output logic out_valid,
    output logic [WIDTH-1:0] out_tag
);
    logic [DEPTH-1:0] valid;
    logic [WIDTH-1:0] tag [0:DEPTH-1];
    assign out_valid = valid[DEPTH-1];
    assign out_tag = tag[DEPTH-1];

    always_ff @(posedge clk) begin
        if (reset) valid <= '0;
        else valid <= {valid[DEPTH-2:0], in_valid};
        tag[0] <= in_tag;
        for (integer i = 1; i < DEPTH; i++) tag[i] <= tag[i-1];
    end
endmodule

module w8_wkv_v2_products #(
    parameter int TAG_BITS = 6,
    parameter bit EXTERNAL_ESCAPE = 0,
    parameter bit HOLD_ESCAPE_INPUT = 0,
    parameter int FAST_OPERAND_BITS = 22,
    parameter bit GROUPED_FINAL_ADD = 0
) (
    input logic clk,
    input logic reset,
    input logic in_valid,
    output logic in_ready,
    input logic [TAG_BITS-1:0] in_tag,
    input logic [3:0][31:0] left, right,
    output logic out_valid,
    output logic used_escape,
    output logic [TAG_BITS-1:0] out_tag,
    output logic [3:0][63:0] products,
    output logic wide_request,
    input logic wide_request_ready,
    output logic signed [31:0] wide_left, wide_right,
    input logic wide_response_valid,
    output logic wide_response_ready,
    input logic signed [67:0] wide_response
);
    typedef enum logic [2:0] {IDLE, CAPTURE, ISSUE_WIDE, WAIT_WIDE, COMPLETE} phase_t;
    phase_t phase;
    logic [3:0] wide_mask, remaining;
    logic [3:0][31:0] saved_left, saved_right;
    logic [3:0][63:0] fast_product, saved_product;
    logic [TAG_BITS-1:0] fast_tag, saved_tag;
    logic fast_valid, fast_needs_escape, wide_ready, wide_valid;
    logic [1:0] next_lane, active_lane;
    logic signed [67:0] wide_product;
    wire signed [31:0] escape_left = HOLD_ESCAPE_INPUT ? left[next_lane] : saved_left[next_lane];
    wire signed [31:0] escape_right = HOLD_ESCAPE_INPUT ? right[next_lane] : saved_right[next_lane];
    localparam int PRODUCT_BITS = 2 * FAST_OPERAND_BITS;

    for (genvar lane = 0; lane < 4; lane++) begin : lane_product
        wire signed [PRODUCT_BITS-1:0] narrow;
        assign wide_mask[lane] = left[lane][31:FAST_OPERAND_BITS] != {(32-FAST_OPERAND_BITS){left[lane][FAST_OPERAND_BITS-1]}} ||
                                 right[lane][31:FAST_OPERAND_BITS] != {(32-FAST_OPERAND_BITS){right[lane][FAST_OPERAND_BITS-1]}};
        w8_wkv_v2_mul22 #(.OPERAND_BITS(FAST_OPERAND_BITS), .GROUPED_FINAL_ADD(GROUPED_FINAL_ADD)) multiplier (
            .clk, .left(left[lane][FAST_OPERAND_BITS-1:0]), .right(right[lane][FAST_OPERAND_BITS-1:0]), .product(narrow)
        );
        assign fast_product[lane] = {{(64-PRODUCT_BITS){narrow[PRODUCT_BITS-1]}}, narrow};
        assign products[lane] = phase == COMPLETE && (!HOLD_ESCAPE_INPUT || wide_mask[lane])
            ? saved_product[lane] : fast_product[lane];
    end

    // The held variant starts a wide operation speculatively, then accepts
    // that input and emits its result together in COMPLETE. The producer must
    // hold in_valid, operands and tag while ready is low. The shared wide-dot
    // owner must flush its outstanding response on the same reset/cancel.
    wire accept_fast = !reset && phase == IDLE && in_valid && (!HOLD_ESCAPE_INPUT || !(|wide_mask));
    assign in_ready = !reset && ((phase == IDLE && (!HOLD_ESCAPE_INPUT || !(|wide_mask))) ||
                                (HOLD_ESCAPE_INPUT && phase == COMPLETE));
    assign used_escape = !reset && phase == COMPLETE;
    assign out_valid = !reset && (used_escape || (fast_valid && !fast_needs_escape));
    assign out_tag = phase == COMPLETE ? (HOLD_ESCAPE_INPUT ? in_tag : saved_tag) : fast_tag;

    w8_wkv_v2_tag #(.WIDTH(TAG_BITS + 1)) track_fast (
        .clk, .reset, .in_valid(accept_fast), .in_tag({|wide_mask, in_tag}),
        .out_valid(fast_valid), .out_tag({fast_needs_escape, fast_tag})
    );

    always_comb begin
        next_lane = 0;
        for (integer i = 3; i >= 0; i--)
            if (remaining[i]) next_lane = 2'(i);
    end

    assign wide_request = EXTERNAL_ESCAPE && !reset && phase == ISSUE_WIDE;
    assign wide_left = EXTERNAL_ESCAPE ? escape_left : 32'b0;
    assign wide_right = EXTERNAL_ESCAPE ? escape_right : 32'b0;
    assign wide_response_ready = EXTERNAL_ESCAPE && !reset && phase == WAIT_WIDE;
    if (EXTERNAL_ESCAPE) begin : external_escape
        assign wide_ready = wide_request_ready;
        assign wide_valid = wide_response_valid && wide_response_ready;
        assign wide_product = wide_response;
    end else begin : local_escape
        w8_wide_projection_dot fallback (
            .clk, .reset, .operand_valid(phase == ISSUE_WIDE), .operand_ready(wide_ready), .operand_last(1'b1),
            .left(escape_left), .right(escape_right),
            .result_valid(wide_valid), .result_ready(1'b1), .result(wide_product)
        );
    end

    // The range check selects control, with a separate payload capture enable.
    always_ff @(posedge clk) begin
        if (!HOLD_ESCAPE_INPUT && in_valid && in_ready) begin
            saved_left <= left;
            saved_right <= right;
            saved_tag <= in_tag;
        end
        if (!HOLD_ESCAPE_INPUT && phase == CAPTURE && fast_valid && fast_needs_escape) saved_product <= fast_product;
        if (phase == WAIT_WIDE && wide_valid) saved_product[active_lane] <= wide_product[63:0];
    end

    always_ff @(posedge clk) begin
        if (reset) phase <= IDLE;
        else begin
            case (phase)
                IDLE: if (in_valid && |wide_mask) begin
                    remaining <= wide_mask;
                    phase <= HOLD_ESCAPE_INPUT ? ISSUE_WIDE : CAPTURE;
                end
                CAPTURE: if (fast_valid && fast_needs_escape) phase <= ISSUE_WIDE;
                ISSUE_WIDE: if (wide_ready) begin
                    remaining[next_lane] <= 0;
                    active_lane <= next_lane;
                    phase <= WAIT_WIDE;
                end
                WAIT_WIDE: if (wide_valid) phase <= remaining == 0 ? COMPLETE : ISSUE_WIDE;
                COMPLETE: phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end

`ifdef W8_WKV_PROTOCOL_CHECKS
    if (HOLD_ESCAPE_INPUT) begin : verify_held_input
        logic [3:0][31:0] held_left, held_right;
        logic [TAG_BITS-1:0] held_tag;
        always_ff @(posedge clk) begin
            if (!reset && phase == IDLE && in_valid && |wide_mask) begin
                held_left <= left;
                held_right <= right;
                held_tag <= in_tag;
            end
            if (!reset && phase != IDLE &&
                (!in_valid || left !== held_left || right !== held_right || in_tag !== held_tag))
                $fatal(1, "The WKV producer changed an unaccepted wide escape packet");
        end
    end
`endif
endmodule
