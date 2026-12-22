// Decode nonnegative, subunit IEEE row scales to the unsigned Q0.24 weight format.
// INT4 vocabulary rows use binary32. Other packed model rows use binary16.
module w8_weight_scale_q24 (
    input  logic fp32,
    input  logic [31:0] ieee_bits,
    output logic [23:0] scale_q24,
    output logic range_error
);
    logic [7:0] exponent32;
    logic [4:0] exponent16;
    logic [23:0] mantissa32, base, remainder, half;
    logic [7:0] down;

    always_comb begin
        exponent32 = ieee_bits[30:23];
        exponent16 = ieee_bits[14:10];
        mantissa32 = {1'b1, ieee_bits[22:0]};
        down = 8'd126 - exponent32;
        base = 0;
        remainder = 0;
        half = 0;
        scale_q24 = 0;
        range_error = 0;
        if (fp32) begin
            if ((ieee_bits[31] && ieee_bits[30:0] != 0) || exponent32 >= 127) begin
                range_error = 1;
            end else if (exponent32 == 126) begin
                scale_q24 = mantissa32;
            end else if (exponent32 >= 102) begin
                base = mantissa32 >> down;
                remainder = mantissa32 - (base << down);
                half = 24'd1 << (down - 1'b1);
                scale_q24 = base + {23'b0, remainder > half || (remainder == half && base[0])};
            end
        end else begin
            if ((ieee_bits[15] && ieee_bits[14:0] != 0) || exponent16 >= 15) begin
                range_error = 1;
            end else if (exponent16 == 0) begin
                scale_q24 = {14'b0, ieee_bits[9:0]};
            end else begin
                scale_q24 = {13'b0, 1'b1, ieee_bits[9:0]} << (exponent16 - 1'b1);
            end
        end
    end
endmodule
