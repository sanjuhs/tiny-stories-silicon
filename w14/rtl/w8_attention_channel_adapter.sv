// Form one channel of the packed head's operand interface from the narrow projections.
module w8_attention_channel_adapter (
    input  logic clk,
    input  logic reset,
    input  logic input_valid,
    output logic input_ready,
    input  logic first_pass,
    input  logic signed [31:0] w2_q16,
    input  logic signed [31:0] a2_q16,
    input  logic signed [31:0] v2_q16,
    input  logic signed [31:0] w0_q16,
    input  logic signed [31:0] a0_q16,
    input  logic signed [31:0] v0_q16,
    input  logic signed [31:0] key_norm_q16,
    input  logic signed [31:0] key_adjust_q16,
    input  logic signed [31:0] saved_first_value_q16,
    input  logic signed [31:0] r_gain_q16,
    input  logic signed [31:0] k_gain_q16,
    input  logic signed [31:0] v_gain_q16,
    output logic channel_valid,
    input  logic channel_ready,
    output logic signed [31:0] decay_input_q16,
    output logic signed [31:0] key_norm_scale_q16,
    output logic signed [31:0] key_adjust_scale_q16,
    output logic signed [31:0] attention_gate_input_q16,
    output logic signed [31:0] value_gate_input_q16,
    output logic signed [31:0] first_value_q16,
    output logic signed [31:0] receptance_gain_q16,
    output logic signed [31:0] key_gain_q16,
    output logic signed [31:0] value_gain_q16,
    output logic saturated
);
    typedef enum logic [2:0] {IDLE, DECAY_BIAS, DECAY_NEGATE, ATTENTION_BIAS, VALUE_BIAS, SEND} phase_t;
    phase_t phase;
    logic first, in_flight;
    logic signed [31:0] w2, a2, v2, w0, a0, v0, decay_sum;
    logic signed [31:0] left, right, arithmetic_value, transported;
    logic arithmetic_ready, arithmetic_valid, arithmetic_saturated;
    wire arithmetic_active = phase != IDLE && phase != SEND;

    assign input_ready = !reset && phase == IDLE;
    assign channel_valid = !reset && phase == SEND;

    always_comb begin
        left = w0;
        right = w2;
        case (phase)
            DECAY_NEGATE: begin left = 0; right = decay_sum; end
            ATTENTION_BIAS: begin left = a0; right = a2; end
            VALUE_BIAS: begin left = v0; right = v2; end
            default: begin end
        endcase
    end

    w8_q16_arithmetic arithmetic (
        .clk, .reset, .req_valid(arithmetic_active && !in_flight), .req_ready(arithmetic_ready),
        .operation(phase == DECAY_NEGATE ? 2'd1 : 2'd0), .left, .right, .product_bias_q16(32'sd0),
        .mul_valid(), .mul_ready(1'b0), .mul_left(), .mul_right(),
        .product_valid(1'b0), .product_ready(), .product(68'sd0),
        .result_valid(arithmetic_valid), .result_ready(arithmetic_active && in_flight),
        .result(arithmetic_value), .saturated(arithmetic_saturated)
    );
    w8_q16_transport boundary (.value(arithmetic_value), .transported);

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            first <= 0;
            in_flight <= 0;
            {w2, a2, v2, w0, a0, v0, decay_sum} <= '0;
            {decay_input_q16, attention_gate_input_q16, value_gate_input_q16, first_value_q16} <= '0;
            {key_norm_scale_q16, key_adjust_scale_q16, receptance_gain_q16, key_gain_q16, value_gain_q16} <= '0;
            saturated <= 0;
        end else if (phase == IDLE) begin
            if (input_valid) begin
                first <= first_pass;
                {w2, a2, v2, w0, a0, v0} <= {w2_q16, a2_q16, v2_q16, w0_q16, a0_q16, v0_q16};
                {key_norm_scale_q16, key_adjust_scale_q16} <= {key_norm_q16, key_adjust_q16};
                {receptance_gain_q16, key_gain_q16, value_gain_q16} <= {r_gain_q16, k_gain_q16, v_gain_q16};
                first_value_q16 <= first_pass ? 32'sd0 : saved_first_value_q16;
                value_gate_input_q16 <= 0;
                saturated <= 0;
                phase <= DECAY_BIAS;
            end
        end else if (phase == SEND) begin
            if (channel_ready) phase <= IDLE;
        end else if (!in_flight) begin
            in_flight <= arithmetic_ready;
        end else if (arithmetic_valid) begin
            in_flight <= 0;
            saturated <= saturated || arithmetic_saturated;
            case (phase)
                DECAY_BIAS: begin
                    decay_sum <= transported;
                    phase <= DECAY_NEGATE;
                end
                DECAY_NEGATE: begin
                    decay_input_q16 <= transported;
                    phase <= ATTENTION_BIAS;
                end
                ATTENTION_BIAS: begin
                    attention_gate_input_q16 <= transported;
                    phase <= first ? SEND : VALUE_BIAS;
                end
                VALUE_BIAS: begin
                    value_gate_input_q16 <= transported;
                    phase <= SEND;
                end
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
