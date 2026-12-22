// Six radix-2 quotient stages for the Q5/Q6 state code contract.
// Each input carries its own scale. One accepted input per clock after fill.
module w8_state_code_quantize_stream (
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
    localparam int QUOTIENT_BITS = 6;
    localparam int OUTPUT_STAGE = QUOTIENT_BITS + 1;
    typedef struct packed {
        logic negative;
        logic invalid;
        logic zero_scale;
        logic too_large;
        logic [5:0] limit;
        logic [39:0] denominator;
        logic [39:0] remainder;
        logic [5:0] quotient;
    } division_t;

    logic [OUTPUT_STAGE:0] valid_stage, ready_stage;
    division_t stage [0:QUOTIENT_BITS];
    wire [31:0] magnitude = value_q16[31] ? ~$unsigned(value_q16) + 1'b1 : $unsigned(value_q16);
    logic [5:0] input_limit;

    always_comb begin
        case (bits)
            4'd5: input_limit = value_q16[31] ? 6'd16 : 6'd15;
            4'd6: input_limit = value_q16[31] ? 6'd32 : 6'd31;
            default: input_limit = 0;
        endcase
    end

    assign req_ready = !reset && ready_stage[0];
    assign resp_valid = !reset && valid_stage[OUTPUT_STAGE];
    for (genvar index = 0; index <= OUTPUT_STAGE; index++) begin : readiness
        assign ready_stage[index] = resp_ready || !(&valid_stage[OUTPUT_STAGE:index]);
    end

    always_ff @(posedge clk) begin
        if (reset) valid_stage[0] <= 0;
        else if (ready_stage[0]) begin
            valid_stage[0] <= req_valid;
            if (req_valid) begin
                stage[0] <= '{value_q16[31], input_limit == 0, scale_q24 == 0, 1'b0, input_limit,
                              scale_q24, {magnitude, 8'b0}, 6'b0};
            end
        end
    end

    for (genvar index = 0; index < QUOTIENT_BITS; index++) begin : divider
        localparam int SHIFT = QUOTIENT_BITS - index - 1;
        wire [44:0] trial = {5'b0, stage[index].denominator} << SHIFT;
        wire [39:0] remainder = stage[index].remainder;
        wire [20:0] low_difference = {1'b0, remainder[19:0]} - {1'b0, trial[19:0]};
        wire [20:0] high_difference = {1'b0, remainder[39:20]} - {1'b0, trial[39:20]};
        wire [19:0] high_with_borrow = remainder[39:20] + ~trial[39:20];
        wire high_equal = remainder[39:20] == trial[39:20];
        wire take_bit = trial[44:40] == 0 && !high_difference[20] && !(low_difference[20] && high_equal);
        wire [19:0] high_result = low_difference[20] ? high_with_borrow : high_difference[19:0];
        division_t next_division;

        always_comb begin
            next_division = stage[index];
            if (index == 0)
                next_division.too_large = {6'b0, remainder[39:6]} >= stage[index].denominator;
            if (take_bit) next_division.remainder = {high_result, low_difference[19:0]};
            next_division.quotient = {stage[index].quotient[4:0], take_bit};
        end

        always_ff @(posedge clk) begin
            if (reset) valid_stage[index + 1] <= 0;
            else if (ready_stage[index + 1]) begin
                valid_stage[index + 1] <= valid_stage[index];
                if (valid_stage[index]) stage[index + 1] <= next_division;
            end
        end
    end

    wire [40:0] double_remainder = {stage[QUOTIENT_BITS].remainder, 1'b0};
    wire [40:0] divisor = {1'b0, stage[QUOTIENT_BITS].denominator};
    wire round_up = double_remainder > divisor ||
                    (double_remainder == divisor && stage[QUOTIENT_BITS].quotient[0]);
    wire [6:0] rounded = {1'b0, stage[QUOTIENT_BITS].quotient} + {6'b0, round_up};
    wire [5:0] limit = stage[QUOTIENT_BITS].limit;
    wire [5:0] clipped = stage[QUOTIENT_BITS].too_large || rounded > {1'b0, limit} ? limit : rounded[5:0];
    wire signed [7:0] signed_code = stage[QUOTIENT_BITS].negative ? -$signed({2'b0, clipped}) : $signed({2'b0, clipped});

    always_ff @(posedge clk) begin
        if (reset) begin
            valid_stage[OUTPUT_STAGE] <= 0;
            code <= 0;
            precision_error <= 0;
        end else if (ready_stage[OUTPUT_STAGE]) begin
            valid_stage[OUTPUT_STAGE] <= valid_stage[QUOTIENT_BITS];
            if (valid_stage[QUOTIENT_BITS]) begin
                precision_error <= stage[QUOTIENT_BITS].invalid;
                code <= stage[QUOTIENT_BITS].invalid || stage[QUOTIENT_BITS].zero_scale ? 0 : signed_code;
            end
        end
    end
endmodule
