// The vector prepass supplies its absolute peak in Q16.16 units.
module w8_activation_quantize (
    input  logic clk,
    input  logic reset,
    input  logic value_valid,
    output logic value_ready,
    input  logic signed [31:0] value_q16,
    input  logic [31:0] peak_q16,
    output logic code_valid,
    input  logic code_ready,
    output logic signed [7:0] code_i8
);
    typedef enum logic [1:0] {IDLE, DIVIDE, ROUND_CODE, SEND} phase_t;
    phase_t phase;
    logic negative;
    logic [31:0] denominator;
    logic [38:0] remainder, trial;
    logic [2:0] steps_remaining;
    logic [6:0] quotient;

    wire [31:0] absolute = value_q16[31] ? (~$unsigned(value_q16) + 1'b1) : $unsigned(value_q16);
    wire [38:0] numerator = {absolute, 7'b0} - {7'b0, absolute};
    wire next_bit = remainder >= trial;
    wire [39:0] double_remainder = {remainder, 1'b0};
    wire [39:0] extended_denominator = {8'b0, denominator};
    wire round_up = double_remainder > extended_denominator ||
                    (double_remainder == extended_denominator && quotient[0]);
    wire signed [7:0] rounded = $signed({1'b0, quotient}) + $signed({7'b0, round_up});

    assign value_ready = phase == IDLE && !reset;
    assign code_valid = phase == SEND && !reset;

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            negative <= 0;
            denominator <= 0;
            remainder <= 0;
            trial <= 0;
            steps_remaining <= 0;
            quotient <= 0;
            code_i8 <= 0;
        end else begin
            case (phase)
                IDLE: if (value_valid) begin
                    if (absolute == 0 || absolute >= peak_q16) begin
                        if (absolute == 0) code_i8 <= 0;
                        else if (value_q16[31]) code_i8 <= -8'sd127;
                        else code_i8 <= 8'sd127;
                        phase <= SEND;
                    end else begin
                        negative <= value_q16[31];
                        denominator <= peak_q16;
                        remainder <= numerator;
                        trial <= {1'b0, peak_q16, 6'b0};
                        steps_remaining <= 3'd7;
                        quotient <= 0;
                        phase <= DIVIDE;
                    end
                end
                DIVIDE: begin
                    quotient <= {quotient[5:0], next_bit};
                    if (next_bit) remainder <= remainder - trial;
                    trial <= trial >> 1;
                    steps_remaining <= steps_remaining - 1'b1;
                    if (steps_remaining == 1) phase <= ROUND_CODE;
                end
                ROUND_CODE: begin
                    code_i8 <= negative ? -rounded : rounded;
                    phase <= SEND;
                end
                SEND: if (code_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
