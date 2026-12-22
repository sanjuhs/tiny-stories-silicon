// Restoring division streams one exact INT8 code per clock when unblocked.
// One backpressure signal freezes all stages, including the exposed result.
module w14_activation_quantize_stream (
    input  logic clk, reset,
    input  logic value_valid,
    output logic value_ready,
    input  logic signed [31:0] value_q16,
    input  logic [31:0] peak_q16,
    output logic code_valid,
    input  logic code_ready,
    output logic signed [7:0] code_i8
);
    logic [8:0] valid;
    logic [38:0] remainder [0:7];
    logic [31:0] denominator [0:7];
    logic [6:0] quotient [0:7];
    logic [7:0] sign_bit, zero, at_limit;
    wire advance = !valid[8] || code_ready;
    wire [31:0] magnitude = value_q16[31] ? -$unsigned(value_q16) : $unsigned(value_q16);
    wire [39:0] round_numerator = {remainder[7], 1'b0};
    wire [39:0] divisor = {8'd0, denominator[7]};
    wire increment = round_numerator > divisor || (round_numerator == divisor && quotient[7][0]);
    wire [7:0] rounded = {1'b0, quotient[7]} + {7'd0, increment};
    wire [7:0] abs_code = zero[7] ? 8'd0 : at_limit[7] ? 8'd127 : rounded;

    assign value_ready = !reset && advance;
    assign code_valid = !reset && valid[8];

    always_ff @(posedge clk) begin
        if (reset) valid <= 0;
        else if (advance) valid <= {valid[7:0], value_valid};
        if (advance) begin
            remainder[0] <= {magnitude, 7'b0} - {7'd0, magnitude};
            denominator[0] <= peak_q16;
            quotient[0] <= 0;
            sign_bit[0] <= value_q16[31];
            zero[0] <= magnitude == 0;
            at_limit[0] <= magnitude >= peak_q16;
            code_i8 <= sign_bit[7] ? -$signed(abs_code) : $signed(abs_code);
        end
    end

    for (genvar stage = 0; stage < 7; stage++) begin : divide
        localparam int SHIFT = 6-stage;
        wire [38:0] trial = {7'd0, denominator[stage]} << SHIFT;
        wire [39:0] difference = {1'b0, remainder[stage]} - {1'b0, trial};
        always_ff @(posedge clk) if (advance) begin
            remainder[stage+1] <= difference[39] ? remainder[stage] : difference[38:0];
            quotient[stage+1] <= {quotient[stage][5:0], !difference[39]};
            denominator[stage+1] <= denominator[stage];
            sign_bit[stage+1] <= sign_bit[stage];
            zero[stage+1] <= zero[stage];
            at_limit[stage+1] <= at_limit[stage];
        end
    end
endmodule
