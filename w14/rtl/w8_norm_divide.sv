module w8_norm_divide (
    input  logic clk,
    input  logic reset,
    input  logic req_valid,
    output logic req_ready,
    input  logic signed [63:0] numerator,
    input  logic [63:0] denominator,
    output logic resp_valid,
    input  logic resp_ready,
    output logic signed [63:0] quotient,
    output logic divide_by_zero,
    output logic overflow,
    output logic inexact,
    output logic rounded_away
);
    logic [6:0] bits_left;
    logic round_result, done, negative;
    logic [63:0] dividend, divisor, magnitude, remainder;
    logic [64:0] extended_divisor, trial, reduced, twice_remainder;
    logic [64:0] rounded_magnitude, signed_limit;
    logic [63:0] negative_numerator;
    logic keep_bit, increment, exceeds_limit;

    assign req_ready = !reset && bits_left == 0 && !round_result && (!done || resp_ready);
    assign resp_valid = !reset && done;

    // Independent carry prefixes for the four 16-bit two's-complement limbs.
    assign negative_numerator[15:0] = ~numerator[15:0] + 16'd1;
    assign negative_numerator[31:16] = ~numerator[31:16] + {15'b0, numerator[15:0] == 0};
    assign negative_numerator[47:32] = ~numerator[47:32] + {15'b0, numerator[31:0] == 0};
    assign negative_numerator[63:48] = ~numerator[63:48] + {15'b0, numerator[47:0] == 0};

    // Restore one quotient bit per cycle. The trial needs 65 bits even though
    // the stored remainder is always smaller than the 64-bit divisor.
    assign extended_divisor = {1'b0, divisor};
    assign trial = {remainder, dividend[63]};
    assign keep_bit = trial >= extended_divisor;
    assign reduced = keep_bit ? trial - extended_divisor : trial;

    assign twice_remainder = {remainder, 1'b0};
    assign increment = (twice_remainder > extended_divisor) ||
                       (twice_remainder == extended_divisor && magnitude[0]);
    assign rounded_magnitude = {1'b0, magnitude} + {{64{1'b0}}, increment};
    assign signed_limit = negative ? 65'h0_8000_0000_0000_0000 : 65'h0_7fff_ffff_ffff_ffff;
    assign exceeds_limit = rounded_magnitude > signed_limit;

    always_ff @(posedge clk) begin
        if (reset) begin
            bits_left <= 0;
            round_result <= 1'b0;
            done <= 1'b0;
            negative <= 1'b0;
            dividend <= 0;
            divisor <= 0;
            magnitude <= 0;
            remainder <= 0;
            quotient <= 0;
            divide_by_zero <= 1'b0;
            overflow <= 1'b0;
            inexact <= 1'b0;
            rounded_away <= 1'b0;
        end else begin
            if (resp_valid && resp_ready)
                done <= 1'b0;

            if (req_valid && req_ready) begin
                if (denominator == 0) begin
                    quotient <= 0;
                    divide_by_zero <= 1'b1;
                    overflow <= 1'b0;
                    inexact <= 1'b0;
                    rounded_away <= 1'b0;
                    done <= 1'b1;
                end else begin
                    negative <= numerator[63];
                    // Two's-complement magnitude stays valid for -2^63.
                    dividend <= numerator[63] ? negative_numerator : $unsigned(numerator);
                    divisor <= denominator;
                    magnitude <= 0;
                    remainder <= 0;
                    bits_left <= 64;
                end
            end else if (bits_left != 0) begin
                dividend <= dividend << 1;
                magnitude <= {magnitude[62:0], keep_bit};
                remainder <= reduced[63:0];
                bits_left <= bits_left - 1'b1;
                if (bits_left == 1)
                    round_result <= 1'b1;
            end else if (round_result) begin
                round_result <= 1'b0;
                done <= 1'b1;
                divide_by_zero <= 1'b0;
                overflow <= exceeds_limit;
                inexact <= remainder != 0;
                rounded_away <= increment;
                if (exceeds_limit)
                    quotient <= negative ? 64'sh8000_0000_0000_0000 : 64'sh7fff_ffff_ffff_ffff;
                else if (negative)
                    quotient <= $signed(~rounded_magnitude[63:0] + 64'd1);
                else
                    quotient <= $signed(rounded_magnitude[63:0]);
            end
        end
    end
endmodule
