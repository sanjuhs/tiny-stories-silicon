// Exact fixed-reference scaling for a dynamically quantized activation vector.
// Input peaks are Q16 absolute magnitudes in [0, 2**31]. First round dot*peak
// divided by 127, then round its product with the unsigned Q0.24 row scale.
module w14_int8_head_scale (
    input  logic clk, reset,
    input  logic dot_valid,
    output logic dot_ready,
    input  logic signed [23:0] dot,
    input  logic [31:0] peak_q16,
    input  logic [23:0] row_scale_q24,
    output logic result_valid,
    input  logic result_ready,
    output logic signed [31:0] result_q16,
    output logic saturated
);
    typedef enum logic [1:0] {WAIT_NUMERATOR, DIVIDE, SEND_QUOTIENT} divide_phase_t;
    divide_phase_t phase;
    logic numerator_valid, numerator_ready, weighted_ready;
    logic [55:0] numerator, digits;
    logic [47:0] quotient;
    logic [6:0] remainder;
    logic [2:0] remaining;
    logic [23:0] peak_scale, quotient_scale;
    logic peak_negative, quotient_negative, weighted_negative;
    logic [71:0] weighted;

    wire [23:0] magnitude = dot[23] ? -$unsigned(dot) : $unsigned(dot);
    wire send = !reset && phase == SEND_QUOTIENT;
    // Each stage advertises its own idle state. A stall at the output stays
    // local for the cycle instead of propagating across the whole scaler.
    assign numerator_ready = !reset && phase == WAIT_NUMERATOR;
    wire take_numerator = numerator_valid && numerator_ready;
    // In radix 128, 128*r + digit = 127*r + (r + digit).
    wire [7:0] digit_sum = {1'b0, remainder} + {1'b0, digits[55:49]};
    wire carry = digit_sum >= 8'd127;
    wire [6:0] quotient_digit = remainder + {6'b0, carry};
    wire [7:0] adjusted = carry ? digit_sum - 8'd127 : digit_sum;
    wire [47:0] rounded_quotient = quotient + {47'd0, remainder >= 7'd64};

    w14_folded_scale_multiply #(.A_LIMBS(2), .PRODUCT_BITS(56)) peak_product (
        .clk, .reset, .input_valid(dot_valid), .input_ready(dot_ready),
        .left(peak_q16), .right(magnitude), .output_valid(numerator_valid),
        .output_ready(numerator_ready), .product(numerator)
    );
    w14_folded_scale_multiply #(.A_LIMBS(3), .PRODUCT_BITS(72)) scaled_product (
        .clk, .reset, .input_valid(send), .input_ready(weighted_ready),
        .left(rounded_quotient), .right(quotient_scale),
        .output_valid(result_valid), .output_ready(result_ready), .product(weighted)
    );

    wire [23:0] fraction = weighted[23:0];
    wire round_up = fraction > 24'h800000 || (fraction == 24'h800000 && weighted[24]);
    wire [32:0] rounded = {1'b0, weighted[55:24]} + {32'd0, round_up};
    wire [32:0] limit = weighted_negative ? 33'd2147483648 : 33'd2147483647;
    assign saturated = (|weighted[71:56]) || rounded > limit;
    assign result_q16 = saturated ? (weighted_negative ? 32'sh80000000 : 32'sh7fffffff) :
                         (weighted_negative ? -$signed(rounded[31:0]) : $signed(rounded[31:0]));

    always_ff @(posedge clk) begin
        if (reset) phase <= WAIT_NUMERATOR;
        else begin
            if (dot_valid && dot_ready) begin
                peak_negative <= dot[23];
                peak_scale <= row_scale_q24;
            end
            if (send && weighted_ready) begin
                weighted_negative <= quotient_negative;
                phase <= WAIT_NUMERATOR;
            end
            if (take_numerator) begin
                digits <= numerator;
                quotient <= '0;
                remainder <= '0;
                remaining <= 3'd7;
                quotient_negative <= peak_negative;
                quotient_scale <= peak_scale;
                phase <= DIVIDE;
            end else if (phase == DIVIDE) begin
                digits <= digits << 7;
                quotient <= {quotient[40:0], quotient_digit};
                remainder <= adjusted[6:0];
                remaining <= remaining - 1'b1;
                if (remaining == 0) phase <= SEND_QUOTIENT;
            end
        end
    end
endmodule

// One registered 16x12 partial product per cycle. A carry-save accumulator
// folds four or six partials, then a two-stage lookahead adder resolves them.
module w14_folded_scale_multiply #(
    parameter int A_LIMBS = 2,
    parameter int PRODUCT_BITS = 56,
    localparam int LEFT_BITS = $clog2(A_LIMBS),
    localparam int POS_BITS = $clog2(A_LIMBS * 2)
) (
    input  logic clk, reset,
    input  logic input_valid,
    output logic input_ready,
    input  logic [16*A_LIMBS-1:0] left,
    input  logic [23:0] right,
    output logic output_valid,
    input  logic output_ready,
    output logic [PRODUCT_BITS-1:0] product
);
    typedef enum logic [2:0] {IDLE, ISSUE, FOLD_LAST, CARRY_FIRST, CARRY_LAST, SEND} multiply_phase_t;
    multiply_phase_t phase;
    logic [16*A_LIMBS-1:0] saved_left, left_digits;
    logic [23:0] right_digits;
    logic [LEFT_BITS-1:0] left_pos;
    logic right_pos, partial_valid;
    logic [POS_BITS-1:0] partial_pos;
    logic [27:0] partial;
    logic [PRODUCT_BITS-1:0] sum, carry, term;
    logic [A_LIMBS*2-1:0][PRODUCT_BITS-1:0] aligned;

    assign input_ready = !reset && phase == IDLE;
    assign output_valid = !reset && phase == SEND;
    for (genvar digit = 0; digit < A_LIMBS * 2; digit++) begin : align_partial
        localparam int SHIFT = 12 * (digit / A_LIMBS) + 16 * (digit % A_LIMBS);
        assign aligned[digit] = partial_pos == POS_BITS'(digit) ? PRODUCT_BITS'(partial) << SHIFT : '0;
    end
    always_comb begin
        term = 0;
        for (int digit = 0; digit < A_LIMBS * 2; digit++) term |= aligned[digit];
    end
    w8_wkv_carry_add #(.LIMB_BITS(PRODUCT_BITS/4)) add (
        .clk, .left(sum), .right(carry), .result(product)
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            partial_valid <= 0;
        end else begin
            partial_valid <= phase == ISSUE;
            if (partial_valid) begin
                sum <= sum ^ carry ^ term;
                carry <= ((sum & carry) | (sum & term) | (carry & term)) << 1;
            end
            if (input_valid && input_ready) begin
                saved_left <= left;
                left_digits <= left;
                right_digits <= right;
                left_pos <= '0;
                right_pos <= 0;
                sum <= '0;
                carry <= '0;
                phase <= ISSUE;
            end else begin
                case (phase)
                    ISSUE: begin
                        partial <= left_digits[15:0] * right_digits[11:0];
                        partial_pos <= POS_BITS'(left_pos) + (right_pos ? POS_BITS'(A_LIMBS) : '0);
                        if (left_pos == LEFT_BITS'(A_LIMBS - 1)) begin
                            left_pos <= '0;
                            left_digits <= saved_left;
                            right_digits <= right_digits >> 12;
                            right_pos <= 1;
                            if (right_pos) phase <= FOLD_LAST;
                        end else begin
                            left_pos <= left_pos + 1'b1;
                            left_digits <= left_digits >> 16;
                        end
                    end
                    FOLD_LAST: phase <= CARRY_FIRST;
                    CARRY_FIRST: phase <= CARRY_LAST;
                    CARRY_LAST: phase <= SEND;
                    SEND: if (output_ready) phase <= IDLE;
                    default: phase <= IDLE;
                endcase
            end
        end
    end
endmodule
