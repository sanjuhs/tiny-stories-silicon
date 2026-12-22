// A rescannable Q16 vector supplies LayerNorm, per-head GroupNorm, or L2 normalization.
module w8_vector_norm (
    input  logic clk,
    input  logic reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic centered_affine,
    input  logic [8:0] vector_length,
    input  logic [31:0] epsilon_q32,
    output logic read_valid,
    input  logic read_ready,
    output logic [8:0] read_index,
    output logic read_affine,
    input  logic value_valid,
    output logic value_ready,
    input  logic signed [31:0] value_q16,
    input  logic signed [31:0] gamma_q16,
    input  logic signed [31:0] beta_q16,
    output logic output_valid,
    input  logic output_ready,
    output logic [8:0] output_index,
    output logic signed [31:0] output_q16,
    output logic done_valid,
    input  logic done_ready,
    output logic done_error,
    output logic saturated
);
    typedef enum logic [4:0] {IDLE, READ, RECEIVE, PROCESS_VALUE, FIND_ABSOLUTE, UPDATE_PEAK,
                              REDUCE_VALUE, REDUCE_ROUND, SQUARE_PARTIALS, SQUARE_MIDDLE, SQUARE_HIGH, ADD_SQUARE, ADVANCE, SCALE_EPSILON,
                              DIVIDE, GET_DIVISION, ROOT, GET_ROOT, AFFINE_PARTIALS, AFFINE_CROSS,
                              AFFINE_MIDDLE, AFFINE_HIGH, AFFINE_ROUND,
                              AFFINE_BIAS_LOW, AFFINE_BIAS_MIDDLE, AFFINE_BIAS_HIGH, FINISH_VALUE,
                              SEND, DONE} phase_t;
    typedef enum logic [1:0] {MEAN, PEAK, VARIANCE, OUTPUT_VALUES} scan_t;
    phase_t phase;
    scan_t scan;

    logic is_centered;
    logic [8:0] length, index;
    logic [31:0] epsilon;
    logic signed [31:0] value, gamma, beta, normalized, mean;
    logic signed [32:0] centered;
    logic signed [63:0] reduction, numerator, divisor, affine_product;
    logic signed [48:0] affine_rounded, affine_biased;
    logic [31:0] affine_low;
    logic signed [31:0] affine_high;
    logic signed [32:0] affine_cross_left, affine_cross_right;
    logic signed [33:0] affine_cross;
    logic affine_carry, beta_carry;
    logic [32:0] peak, absolute;
    logic [5:0] scale_shift, selected_shift;
    logic signed [26:0] reduced_value;
    logic signed [32:0] reduced_floor;
    logic reduce_round_up;
    logic [53:0] square;
    logic [27:0] square_low;
    logic signed [27:0] square_cross;
    logic [25:0] square_high;
    logic square_carry;
    logic [31:0] length_root;
    logic [63:0] radicand;
    logic [63:0] epsilon_after_scale;
    logic div_req_ready, div_resp_valid, div_zero, div_overflow, sqrt_req_ready, sqrt_resp_valid;
    logic signed [63:0] quotient;
    logic [31:0] root;

    function automatic logic signed [63:0] rounded_shift(input logic signed [63:0] x, input logic [5:0] amount);
        logic signed [63:0] integer_part;
        logic [63:0] residual, half;
        begin
            if (amount == 0) begin
                rounded_shift = x;
            end else begin
                integer_part = x >>> amount;
                residual = $unsigned(x) & ((64'd1 << amount) - 1'b1);
                half = 64'd1 << (amount - 1'b1);
                rounded_shift = integer_part + $signed({63'b0, residual > half || (residual == half && integer_part[0])});
            end
        end
    endfunction

    wire signed [63:0] sign_extended = {{32{value[31]}}, value};
    wire signed [32:0] centered_difference = $signed({value[31], value}) - $signed({mean[31], mean});
    wire signed [32:0] reduced_quotient = centered >>> scale_shift;
    wire [32:0] reduced_residue = $unsigned(centered) & ((33'd1 << scale_shift) - 1'b1);
    wire [32:0] reduced_half = 33'd1 << (scale_shift - 1'b1);
    wire signed [32:0] reduced_input = reduced_floor + $signed({32'b0, reduce_round_up});
    wire signed [12:0] reduced_upper = reduced_value[26:14];
    wire signed [14:0] reduced_lower = {1'b0, reduced_value[13:0]};
    wire [13:0] square_middle = {1'b0, square_low[27:15]} + {1'b0, square_cross[12:0]};
    wire [25:0] square_upper = square_high + {{11{square_cross[27]}}, square_cross[27:13]} + {25'b0, square_carry};
    wire [63:0] scaled_epsilon = $unsigned(rounded_shift($signed({32'b0, epsilon}), scale_shift << 1));
    wire signed [15:0] normalized_high = normalized[31:16];
    wire signed [15:0] gamma_high = gamma[31:16];
    wire signed [16:0] normalized_low = {1'b0, normalized[15:0]};
    wire signed [16:0] gamma_low = {1'b0, gamma[15:0]};
    wire [16:0] affine_middle = {1'b0, affine_low[31:16]} + {1'b0, affine_cross[15:0]};
    wire [31:0] merged_high = $unsigned(affine_high) + {{14{affine_cross[33]}}, affine_cross[33:16]} +
                              {31'b0, affine_carry};
    wire [16:0] beta_low_sum = {1'b0, affine_rounded[15:0]} + {1'b0, beta[15:0]};
    wire [16:0] beta_middle_sum = {1'b0, affine_rounded[31:16]} + {1'b0, beta[31:16]} +
                                 {16'b0, beta_carry};
    wire [16:0] beta_high_sum = affine_rounded[48:32] + {17{beta[31]}} + {16'b0, beta_carry};
    wire signed [63:0] final_value = is_centered ? $signed({{15{affine_biased[48]}}, affine_biased}) :
                                                 $signed({{32{normalized[31]}}, normalized});
    wire last_index = index == length - 1'b1;

    always_comb begin
        selected_shift = 0;
        for (integer bit_index = 25; bit_index < 33; bit_index++) begin
            if (peak[bit_index]) selected_shift = 6'(bit_index - 24);
        end
    end

    assign start_ready = !reset && phase == IDLE;
    assign read_valid = !reset && phase == READ;
    assign read_index = index;
    assign read_affine = scan == OUTPUT_VALUES && is_centered;
    assign value_ready = !reset && phase == RECEIVE;
    assign output_valid = !reset && phase == SEND;
    assign output_index = index;
    assign done_valid = !reset && phase == DONE;

    w8_norm_divide divide (
        .clk, .reset, .req_valid(phase == DIVIDE), .req_ready(div_req_ready), .numerator,
        .denominator(divisor), .resp_valid(div_resp_valid), .resp_ready(phase == GET_DIVISION),
        .quotient, .divide_by_zero(div_zero), .overflow(div_overflow), .inexact(), .rounded_away()
    );
    w8_norm_isqrt square_root (
        .clk, .reset, .req_valid(phase == ROOT), .req_ready(sqrt_req_ready), .radicand,
        .resp_valid(sqrt_resp_valid), .resp_ready(phase == GET_ROOT), .root, .remainder()
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            scan <= MEAN;
            is_centered <= 0;
            length <= 0;
            index <= 0;
            epsilon <= 0;
            value <= 0;
            gamma <= 0;
            beta <= 0;
            normalized <= 0;
            mean <= 0;
            centered <= 0;
            reduction <= 0;
            numerator <= 0;
            divisor <= 0;
            affine_product <= 0;
            affine_rounded <= 0;
            affine_biased <= 0;
            affine_low <= 0;
            affine_high <= 0;
            affine_cross_left <= 0;
            affine_cross_right <= 0;
            affine_cross <= 0;
            affine_carry <= 0;
            beta_carry <= 0;
            peak <= 0;
            absolute <= 0;
            scale_shift <= 0;
            reduced_value <= 0;
            reduced_floor <= 0;
            reduce_round_up <= 0;
            square <= 0;
            square_low <= 0;
            square_cross <= 0;
            square_high <= 0;
            square_carry <= 0;
            length_root <= 0;
            radicand <= 0;
            epsilon_after_scale <= 0;
            done_error <= 0;
            output_q16 <= 0;
            saturated <= 0;
        end else begin
            case (phase)
                IDLE: if (start_valid) begin
                    length <= vector_length;
                    epsilon <= epsilon_q32;
                    is_centered <= centered_affine;
                    scan <= centered_affine ? MEAN : PEAK;
                    index <= 0;
                    mean <= 0;
                    reduction <= 0;
                    peak <= 0;
                    saturated <= 0;
                    done_error <= vector_length == 0 || vector_length > 384;
                    phase <= vector_length == 0 || vector_length > 384 ? DONE : READ;
                end
                READ: if (read_ready) phase <= RECEIVE;
                RECEIVE: if (value_valid) begin
                    value <= value_q16;
                    gamma <= gamma_q16;
                    beta <= beta_q16;
                    phase <= PROCESS_VALUE;
                end
                PROCESS_VALUE: begin
                    if (scan == MEAN) begin
                        reduction <= reduction + sign_extended;
                        phase <= ADVANCE;
                    end else begin
                        centered <= centered_difference;
                        phase <= scan == PEAK ? FIND_ABSOLUTE : REDUCE_VALUE;
                    end
                end
                FIND_ABSOLUTE: begin
                    absolute <= centered[32] ? ~$unsigned(centered) + 1'b1 : $unsigned(centered);
                    phase <= UPDATE_PEAK;
                end
                UPDATE_PEAK: begin
                    if (absolute > peak) peak <= absolute;
                    phase <= ADVANCE;
                end
                REDUCE_VALUE: begin
                    reduced_floor <= reduced_quotient;
                    reduce_round_up <= scale_shift != 0 &&
                                       (reduced_residue > reduced_half || (reduced_residue == reduced_half && reduced_quotient[0]));
                    phase <= REDUCE_ROUND;
                end
                REDUCE_ROUND: begin
                    if (scan == VARIANCE) begin
                        reduced_value <= reduced_input[26:0];
                        phase <= SQUARE_PARTIALS;
                    end else begin
                        numerator <= $signed({{15{reduced_input[32]}}, reduced_input, 16'b0});
                        divisor <= {32'b0, length_root};
                        phase <= DIVIDE;
                    end
                end
                SQUARE_PARTIALS: begin
                    square_low <= reduced_value[13:0] * reduced_value[13:0];
                    square_cross <= reduced_upper * reduced_lower;
                    square_high <= reduced_upper * reduced_upper;
                    phase <= SQUARE_MIDDLE;
                end
                SQUARE_MIDDLE: begin
                    square[27:0] <= {square_middle[12:0], square_low[14:0]};
                    square_carry <= square_middle[13];
                    phase <= SQUARE_HIGH;
                end
                SQUARE_HIGH: begin
                    square[53:28] <= square_upper;
                    phase <= ADD_SQUARE;
                end
                ADD_SQUARE: begin
                    reduction <= reduction + $signed({10'b0, square});
                    phase <= ADVANCE;
                end
                ADVANCE: begin
                    if (!last_index) begin
                        index <= index + 1'b1;
                        phase <= READ;
                    end else begin
                        index <= 0;
                        if (scan == PEAK) begin
                            scale_shift <= selected_shift;
                            scan <= VARIANCE;
                            reduction <= 0;
                            phase <= SCALE_EPSILON;
                        end else if (scan == VARIANCE && !is_centered) begin
                            radicand <= reduction;
                            phase <= ROOT;
                        end else begin
                            numerator <= reduction;
                            divisor <= {55'b0, length};
                            phase <= DIVIDE;
                        end
                    end
                end
                SCALE_EPSILON: begin
                    epsilon_after_scale <= scaled_epsilon;
                    phase <= READ;
                end
                DIVIDE: if (div_req_ready) phase <= GET_DIVISION;
                GET_DIVISION: if (div_resp_valid) begin
                    if (div_zero || div_overflow) begin
                        done_error <= 1;
                        phase <= DONE;
                    end else if (scan == MEAN) begin
                        mean <= quotient[31:0];
                        scan <= PEAK;
                        phase <= READ;
                    end else if (scan == VARIANCE) begin
                        radicand <= $unsigned(quotient) + epsilon_after_scale;
                        phase <= ROOT;
                    end else if (quotient < -64'sd2147483648 || quotient > 64'sd2147483647) begin
                        done_error <= 1;
                        phase <= DONE;
                    end else begin
                        normalized <= quotient[31:0];
                        phase <= is_centered ? AFFINE_PARTIALS : FINISH_VALUE;
                    end
                end
                ROOT: if (sqrt_req_ready) phase <= GET_ROOT;
                GET_ROOT: if (sqrt_resp_valid) begin
                    length_root <= root == 0 ? 32'd1 : root;
                    scan <= OUTPUT_VALUES;
                    phase <= READ;
                end
                AFFINE_PARTIALS: begin
                    affine_low <= normalized[15:0] * gamma[15:0];
                    affine_cross_left <= normalized_high * gamma_low;
                    affine_cross_right <= gamma_high * normalized_low;
                    affine_high <= normalized_high * gamma_high;
                    phase <= AFFINE_CROSS;
                end
                AFFINE_CROSS: begin
                    affine_cross <= affine_cross_left + affine_cross_right;
                    phase <= AFFINE_MIDDLE;
                end
                AFFINE_MIDDLE: begin
                    affine_product[31:0] <= {affine_middle[15:0], affine_low[15:0]};
                    affine_carry <= affine_middle[16];
                    phase <= AFFINE_HIGH;
                end
                AFFINE_HIGH: begin
                    affine_product[63:32] <= merged_high;
                    phase <= AFFINE_ROUND;
                end
                AFFINE_ROUND: begin
                    affine_rounded <= 49'(rounded_shift(affine_product, 6'd16));
                    phase <= AFFINE_BIAS_LOW;
                end
                AFFINE_BIAS_LOW: begin
                    {beta_carry, affine_biased[15:0]} <= beta_low_sum;
                    phase <= AFFINE_BIAS_MIDDLE;
                end
                AFFINE_BIAS_MIDDLE: begin
                    {beta_carry, affine_biased[31:16]} <= beta_middle_sum;
                    phase <= AFFINE_BIAS_HIGH;
                end
                AFFINE_BIAS_HIGH: begin
                    affine_biased[48:32] <= beta_high_sum;
                    phase <= FINISH_VALUE;
                end
                FINISH_VALUE: begin
                    if (final_value < -64'sd2147483648) begin
                        output_q16 <= 32'sh80000000;
                        saturated <= 1;
                    end else if (final_value > 64'sd2147483647) begin
                        output_q16 <= 32'sh7fffffff;
                        saturated <= 1;
                    end else begin
                        output_q16 <= final_value[31:0];
                    end
                    phase <= SEND;
                end
                SEND: if (output_ready) begin
                    index <= index + 1'b1;
                    phase <= last_index ? DONE : READ;
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
