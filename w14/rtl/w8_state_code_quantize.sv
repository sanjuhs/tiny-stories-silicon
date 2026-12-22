module w8_state_code_quantize (
    input  logic clk,
    input  logic reset,
    input  logic req_valid,
    output logic req_ready,
    input  logic signed [31:0] value_q16,
    input  logic [39:0] scale_q24,
    input  logic [3:0] bits,
    output logic resp_valid,
    input  logic resp_ready,
    output logic signed [7:0] code,
    output logic precision_error
);
    typedef enum logic [1:0] {IDLE, DIVIDE, ROUND_CODE, SEND} phase_t;
    phase_t phase;

    logic negative;
    logic [39:0] denominator, remainder;
    logic [45:0] trial;
    logic [2:0] steps_remaining;
    logic [6:0] quotient;
    logic [7:0] limit, input_limit;

    wire [31:0] absolute = value_q16[31] ? ~$unsigned(value_q16) + 1'b1 : $unsigned(value_q16);
    wire [39:0] numerator = {absolute, 8'b0};
    // On the first divide cycle the stored numerator has eight trailing zero bits.
    wire whole_at_least_128 = {7'b0, remainder[39:7]} >= denominator;

    // Compute both upper results alongside the lower borrow, then select the
    // proper one. A nonzero high trial or a final borrow rejects the trial.
    wire [20:0] subtract_low = {1'b0, remainder[19:0]} - {1'b0, trial[19:0]};
    wire [20:0] subtract_high = {1'b0, remainder[39:20]} - {1'b0, trial[39:20]};
    wire [19:0] subtract_high_with_borrow = remainder[39:20] + ~trial[39:20];
    wire high_equal = remainder[39:20] == trial[39:20];
    wire next_bit = trial[45:40] == 0 && !subtract_high[20] && !(high_equal && subtract_low[20]);
    wire [19:0] next_high = subtract_low[20] ? subtract_high_with_borrow : subtract_high[19:0];
    wire [40:0] double_remainder = {remainder, 1'b0};
    wire [40:0] extended_denominator = {1'b0, denominator};
    wire round_up = double_remainder > extended_denominator ||
                    (double_remainder == extended_denominator && quotient[0]);
    wire [7:0] rounded = {1'b0, quotient} + {7'b0, round_up};
    wire [7:0] clipped = rounded > limit ? limit : rounded;

    always_comb begin
        case (bits)
            4'd5: input_limit = value_q16[31] ? 8'd16 : 8'd15;
            4'd6: input_limit = value_q16[31] ? 8'd32 : 8'd31;
            4'd8: input_limit = value_q16[31] ? 8'd128 : 8'd127;
            default: input_limit = 0;
        endcase
    end

    assign req_ready = phase == IDLE && !reset;
    assign resp_valid = phase == SEND && !reset;

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            negative <= 0;
            denominator <= 0;
            remainder <= 0;
            trial <= 0;
            steps_remaining <= 0;
            quotient <= 0;
            limit <= 0;
            code <= 0;
            precision_error <= 0;
        end else begin
            case (phase)
                IDLE: if (req_valid) begin
                    precision_error <= input_limit == 0;
                    negative <= value_q16[31];
                    denominator <= scale_q24;
                    remainder <= numerator;
                    trial <= {scale_q24, 6'b0};
                    steps_remaining <= 7;
                    quotient <= 0;
                    limit <= input_limit;
                    if (input_limit == 0 || scale_q24 == 0 || value_q16 == 0) begin
                        code <= 0;
                        phase <= SEND;
                    end else begin
                        phase <= DIVIDE;
                    end
                end
                DIVIDE: begin
                    quotient <= {quotient[5:0], next_bit};
                    if (next_bit) remainder <= {next_high, subtract_low[19:0]};
                    trial <= trial >> 1;
                    steps_remaining <= steps_remaining - 1'b1;
                    if (steps_remaining == 7 && whole_at_least_128) begin
                        code <= negative ? ~$signed(limit) + 8'sd1 : $signed(limit);
                        phase <= SEND;
                    end else if (steps_remaining == 1) begin
                        phase <= ROUND_CODE;
                    end
                end
                ROUND_CODE: begin
                    code <= negative ? ~$signed(clipped) + 8'sd1 : $signed(clipped);
                    phase <= SEND;
                end
                SEND: if (resp_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
