// Accumulate the head bonus, then add it to normalized WKV and apply the gate.
module w8_wkv_output_blend (
    input  logic clk,
    input  logic reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic channel_valid,
    output logic channel_ready,
    output logic apply_phase,
    output logic [3:0] channel_index,
    input  logic signed [31:0] receptance_q16,
    input  logic signed [31:0] key_q16,
    input  logic signed [31:0] bonus_weight_q16,
    input  logic signed [31:0] norm_q16,
    input  logic signed [31:0] value_q16,
    input  logic signed [31:0] output_gate_q16,
    output logic result_valid,
    input  logic result_ready,
    output logic signed [31:0] result_q16,
    output logic done_valid,
    input  logic done_ready,
    output logic saturated,
    output logic mul_valid,
    input  logic mul_ready,
    output logic signed [31:0] mul_left,
    output logic signed [31:0] mul_right,
    input  logic product_valid,
    output logic product_ready,
    input  logic signed [67:0] product
);
    typedef enum logic [2:0] {IDLE, TAKE_CHANNEL, ISSUE, WAIT_ARITHMETIC, EMIT, DONE} phase_t;
    typedef enum logic [2:0] {KEY_PRODUCT, WEIGHT_PRODUCT, APPLY_BONUS, ADD_NORM, APPLY_GATE} step_t;
    phase_t phase;
    step_t step;
    logic signed [31:0] first, second, third, intermediate, bonus;
    logic signed [35:0] total_bonus;
    logic signed [31:0] left, right, arithmetic_result;
    logic arithmetic_ready, arithmetic_valid, arithmetic_saturated;
    wire signed [35:0] sum = total_bonus + $signed({{4{arithmetic_result[31]}}, arithmetic_result});
    wire overflow = sum > 36'sd2147483647 || sum < -36'sd2147483648;
    wire last_channel = channel_index == 15;

    assign start_ready = !reset && phase == IDLE;
    assign channel_ready = !reset && phase == TAKE_CHANNEL;
    assign result_valid = !reset && phase == EMIT;
    assign done_valid = !reset && phase == DONE;

    always_comb begin
        left = first;
        right = second;
        case (step)
            WEIGHT_PRODUCT: begin left = intermediate; right = third; end
            APPLY_BONUS: begin left = bonus; right = second; end
            ADD_NORM: right = intermediate;
            APPLY_GATE: begin left = intermediate; right = third; end
            default: begin end
        endcase
    end

    w8_q16_arithmetic scalar (
        .clk, .reset, .req_valid(phase == ISSUE), .req_ready(arithmetic_ready),
        .operation(step == ADD_NORM ? 2'd0 : 2'd2), .left, .right, .product_bias_q16(32'sd0),
        .mul_valid, .mul_ready, .mul_left, .mul_right, .product_valid, .product_ready, .product,
        .result_valid(arithmetic_valid), .result_ready(phase == WAIT_ARITHMETIC), .result(arithmetic_result),
        .saturated(arithmetic_saturated)
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            step <= KEY_PRODUCT;
            apply_phase <= 0;
            channel_index <= 0;
            first <= 0;
            second <= 0;
            third <= 0;
            intermediate <= 0;
            bonus <= 0;
            total_bonus <= 0;
            result_q16 <= 0;
            saturated <= 0;
        end else begin
            case (phase)
                IDLE: if (start_valid) begin
                    apply_phase <= 0;
                    channel_index <= 0;
                    total_bonus <= 0;
                    saturated <= 0;
                    phase <= TAKE_CHANNEL;
                end
                TAKE_CHANNEL: if (channel_valid) begin
                    first <= apply_phase ? norm_q16 : receptance_q16;
                    second <= apply_phase ? value_q16 : key_q16;
                    third <= apply_phase ? output_gate_q16 : bonus_weight_q16;
                    step <= apply_phase ? APPLY_BONUS : KEY_PRODUCT;
                    phase <= ISSUE;
                end
                ISSUE: if (arithmetic_ready) phase <= WAIT_ARITHMETIC;
                WAIT_ARITHMETIC: if (arithmetic_valid) begin
                    intermediate <= arithmetic_result;
                    saturated <= saturated || arithmetic_saturated;
                    phase <= ISSUE;
                    case (step)
                        KEY_PRODUCT: step <= WEIGHT_PRODUCT;
                        WEIGHT_PRODUCT: begin
                            total_bonus <= sum;
                            channel_index <= channel_index + 1'b1;
                            phase <= TAKE_CHANNEL;
                            if (last_channel) begin
                                apply_phase <= 1;
                                bonus <= overflow ? (sum[35] ? 32'sh80000000 : 32'sh7fffffff) : sum[31:0];
                                saturated <= saturated || arithmetic_saturated || overflow;
                            end
                        end
                        APPLY_BONUS: step <= ADD_NORM;
                        ADD_NORM: step <= APPLY_GATE;
                        APPLY_GATE: begin result_q16 <= arithmetic_result; phase <= EMIT; end
                        default: phase <= DONE;
                    endcase
                end
                EMIT: if (result_ready) begin
                    channel_index <= channel_index + 1'b1;
                    phase <= last_channel ? DONE : TAKE_CHANNEL;
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
