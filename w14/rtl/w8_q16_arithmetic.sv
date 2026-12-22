// Elementwise arithmetic shares the wide signed multiplier used by the vocabulary path.
module w8_q16_arithmetic #(
    parameter bit PRODUCT_BIAS = 0
) (
    input  logic clk,
    input  logic reset,
    input  logic req_valid,
    output logic req_ready,
    input  logic [1:0] operation,
    input  logic signed [31:0] left,
    input  logic signed [31:0] right,
    input  logic signed [31:0] product_bias_q16,
    output logic mul_valid,
    input  logic mul_ready,
    output logic signed [31:0] mul_left,
    output logic signed [31:0] mul_right,
    input  logic product_valid,
    output logic product_ready,
    input  logic signed [67:0] product,
    output logic result_valid,
    input  logic result_ready,
    output logic signed [31:0] result,
    output logic saturated
);
    localparam logic [1:0] ADD = 0, SUB = 1, MUL = 2, GAIN = 3;
    typedef enum logic [2:0] {IDLE, ISSUE, WAIT_PRODUCT, GAIN_BIAS, ROUND, SATURATE, SEND} phase_t;
    phase_t phase;
    logic gain;
    logic signed [31:0] product_bias;
    logic signed [51:0] integer_part;
    logic [15:0] fraction;
    wire signed [51:0] left_extended = {{20{left[31]}}, left};
    wire signed [51:0] right_extended = {{20{right[31]}}, right};
    wire signed [51:0] saved_left = {{20{mul_left[31]}}, mul_left};
    wire signed [51:0] saved_bias = {{20{product_bias[31]}}, product_bias};
    wire round_up = fraction > 16'h8000 || (fraction == 16'h8000 && integer_part[0]);

    assign req_ready = !reset && phase == IDLE;
    assign mul_valid = !reset && phase == ISSUE;
    assign product_ready = !reset && phase == WAIT_PRODUCT;
    assign result_valid = !reset && phase == SEND;

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            gain <= 0;
            product_bias <= 0;
            integer_part <= 0;
            fraction <= 0;
            mul_left <= 0;
            mul_right <= 0;
            result <= 0;
            saturated <= 0;
        end else begin
            case (phase)
                IDLE: if (req_valid) begin
                    case (operation)
                        ADD, SUB: begin
                            integer_part <= operation == SUB ? left_extended - right_extended : left_extended + right_extended;
                            phase <= SATURATE;
                        end
                        MUL, GAIN: begin
                            mul_left <= left;
                            mul_right <= right;
                            gain <= operation == GAIN;
                            product_bias <= PRODUCT_BIAS ? product_bias_q16 : 0;
                            phase <= ISSUE;
                        end
                        default: phase <= IDLE;
                    endcase
                end
                ISSUE: if (mul_ready) phase <= WAIT_PRODUCT;
                WAIT_PRODUCT: if (product_valid) begin
                    integer_part <= product[67:16];
                    fraction <= product[15:0];
                    phase <= gain || PRODUCT_BIAS ? GAIN_BIAS : ROUND;
                end
                GAIN_BIAS: begin
                    integer_part <= integer_part + (gain ? saved_left : 52'sd0) + saved_bias;
                    phase <= ROUND;
                end
                ROUND: begin
                    integer_part <= integer_part + $signed({51'b0, round_up});
                    phase <= SATURATE;
                end
                SATURATE: begin
                    saturated <= integer_part < -52'sd2147483648 || integer_part > 52'sd2147483647;
                    if (integer_part < -52'sd2147483648) result <= 32'sh80000000;
                    else if (integer_part > 52'sd2147483647) result <= 32'sh7fffffff;
                    else result <= integer_part[31:0];
                    phase <= SEND;
                end
                SEND: if (result_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule

// Match the scored reference's FP32 transport between Q16.16 operators.
module w8_q16_transport (
    input  logic signed [31:0] value,
    output logic signed [31:0] transported
);
    logic [31:0] precision, rounded;
    logic [8:0] step, discarded_mask, remainder, midpoint;
    logic round_up;
    logic [3:0] shift;

    always_comb begin
        // The complemented negative word differs from its absolute value by one.
        // It changes the precision only at exact powers of two, which need no rounding.
        precision = $unsigned(value) ^ {32{value[31]}};
        shift = 0;
        for (int bit_index = 24; bit_index < 32; ++bit_index)
            if (precision[bit_index]) shift = 4'(bit_index - 23);
        step = 9'd1 << shift;
        discarded_mask = step - 1'b1;
        remainder = $unsigned(value[8:0]) & discarded_mask;
        midpoint = step >> 1;
        round_up = remainder > midpoint || (remainder == midpoint && |(value[8:0] & step));
        // Round in two's complement by adding one step to the lower multiple when needed.
        rounded = ($unsigned(value) + (round_up ? {23'b0, step} : 32'b0)) & ~{23'b0, discarded_mask};
        if (shift == 0) transported = value;
        else if (!value[31] && rounded[31]) transported = 32'sh7fffffff;
        else transported = $signed(rounded);
    end
endmodule
