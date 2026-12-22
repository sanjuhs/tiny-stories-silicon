// Channel operations around the WKV head. The caller schedules the per-head L2
// normalization between KEY_PRENORM and the use of its normalized result.
module w8_attention_vector_math (
    input  logic clk,
    input  logic reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic [3:0] operation,
    input  logic signed [31:0] value_q16,
    input  logic signed [31:0] coefficient_q16,
    input  logic signed [31:0] auxiliary_q16,
    output logic result_valid,
    input  logic result_ready,
    output logic signed [31:0] result_q16,
    output logic saturated,
    output logic mul_valid,
    input  logic mul_ready,
    output logic signed [31:0] mul_left,
    output logic signed [31:0] mul_right,
    input  logic product_valid,
    output logic product_ready,
    input  logic signed [67:0] product,
    output logic table_req_valid,
    input  logic table_req_ready,
    output logic [9:0] table_word_address,
    input  logic table_resp_valid,
    output logic table_resp_ready,
    input  logic signed [31:0] table_word_q16
);
    localparam logic [3:0] KEY_PRENORM = 0, KEY_UPDATE = 1, VALUE_BLEND = 2, DECAY = 3,
                           SIGMOID = 4, SHIFT_BLEND = 5, GATE_PRODUCT = 6, NEGATE = 7, GAIN = 8;
    localparam logic [1:0] ADD = 0, SUB = 1, MUL = 2, APPLY_GAIN = 3;
    localparam logic signed [31:0] ONE = 32'sd65536, NEG_HALF = -32'sd32768;
    typedef enum logic [3:0] {
        IDLE, MULTIPLY, NEGATE_VALUE, KEY_SUBTRACT, KEY_ADJUST, KEY_OFFSET, KEY_APPLY,
        VALUE_DIFFERENCE, BLEND_MULTIPLY, BLEND_ADD, DECAY_SOFTPLUS, DECAY_OFFSET,
        DECAY_EXPONENT, GATE_SIGMOID, SCALE_GAIN, EMIT
    } phase_t;
    phase_t phase;
    logic inflight;
    logic signed [31:0] value, coefficient, auxiliary, temporary;
    logic [1:0] arithmetic_operation, activation_operation;
    logic signed [31:0] arithmetic_left, arithmetic_right, arithmetic_result, activation_result;
    logic arithmetic_request, arithmetic_ready, arithmetic_valid, arithmetic_saturates;
    logic activation_request, activation_ready, activation_valid;
    wire lookup = phase == DECAY_SOFTPLUS || phase == DECAY_EXPONENT || phase == GATE_SIGMOID;
    wire arithmetic = phase != IDLE && phase != EMIT && !lookup;

    assign start_ready = !reset && phase == IDLE;
    assign result_valid = !reset && phase == EMIT;
    assign arithmetic_request = !reset && arithmetic && !inflight;
    assign activation_request = !reset && lookup && !inflight;
    assign activation_operation = phase == DECAY_SOFTPLUS ? 2'd2 : phase == DECAY_EXPONENT ? 2'd3 : 2'd1;

    always_comb begin
        arithmetic_operation = MUL;
        arithmetic_left = value;
        arithmetic_right = coefficient;
        case (phase)
            NEGATE_VALUE: begin arithmetic_operation = SUB; arithmetic_left = 0; arithmetic_right = value; end
            SCALE_GAIN: arithmetic_operation = APPLY_GAIN;
            KEY_SUBTRACT: begin arithmetic_operation = SUB; arithmetic_left = auxiliary; arithmetic_right = ONE; end
            KEY_ADJUST: arithmetic_left = temporary;
            KEY_OFFSET: begin arithmetic_operation = ADD; arithmetic_left = temporary; arithmetic_right = ONE; end
            KEY_APPLY: arithmetic_right = temporary;
            VALUE_DIFFERENCE: begin
                arithmetic_operation = SUB; arithmetic_left = auxiliary; arithmetic_right = value;
            end
            BLEND_MULTIPLY: arithmetic_left = temporary;
            BLEND_ADD: begin arithmetic_operation = ADD; arithmetic_right = temporary; end
            DECAY_OFFSET: begin
                arithmetic_operation = SUB; arithmetic_left = NEG_HALF; arithmetic_right = temporary;
            end
            default: begin end
        endcase
    end

    w8_q16_arithmetic scalar (
        .clk, .reset, .req_valid(arithmetic_request), .req_ready(arithmetic_ready), .operation(arithmetic_operation),
        .left(arithmetic_left), .right(arithmetic_right), .product_bias_q16(32'sd0),
        .mul_valid, .mul_ready, .mul_left, .mul_right, .product_valid, .product_ready, .product,
        .result_valid(arithmetic_valid), .result_ready(arithmetic && inflight), .result(arithmetic_result),
        .saturated(arithmetic_saturates)
    );

    w8_activation_interp table_interpolation (
        .clk, .reset, .input_valid(activation_request), .input_ready(activation_ready), .operation(activation_operation),
        .input_q16(phase == GATE_SIGMOID ? value : temporary),
        .table_req_valid, .table_req_ready, .table_word_address, .table_resp_valid, .table_resp_ready, .table_word_q16,
        .result_valid(activation_valid), .result_ready(lookup && inflight), .result_q16(activation_result)
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            inflight <= 0;
            value <= 0;
            coefficient <= 0;
            auxiliary <= 0;
            temporary <= 0;
            result_q16 <= 0;
            saturated <= 0;
        end else if (phase == IDLE) begin
            if (start_valid) begin
                value <= value_q16;
                coefficient <= coefficient_q16;
                auxiliary <= auxiliary_q16;
                // DECAY expects the negated w0 + w2 input used by softplus.
                temporary <= operation == DECAY ? value_q16 : auxiliary_q16;
                saturated <= 0;
                case (operation)
                    KEY_PRENORM, GATE_PRODUCT: phase <= MULTIPLY;
                    KEY_UPDATE: phase <= KEY_SUBTRACT;
                    VALUE_BLEND: phase <= VALUE_DIFFERENCE;
                    SHIFT_BLEND: phase <= BLEND_MULTIPLY;
                    DECAY: phase <= DECAY_SOFTPLUS;
                    SIGMOID: phase <= GATE_SIGMOID;
                    NEGATE: phase <= NEGATE_VALUE;
                    GAIN: phase <= SCALE_GAIN;
                    default: begin
                        result_q16 <= 0;
                        saturated <= 1;
                        phase <= EMIT;
                    end
                endcase
            end
        end else if (phase == EMIT) begin
            if (result_ready) phase <= IDLE;
        end else if (!inflight) begin
            inflight <= (arithmetic_request && arithmetic_ready) || (activation_request && activation_ready);
        end else if (lookup ? activation_valid : arithmetic_valid) begin
            inflight <= 0;
            temporary <= lookup ? activation_result : arithmetic_result;
            saturated <= saturated || (arithmetic && arithmetic_saturates);
            case (phase)
                KEY_SUBTRACT: phase <= KEY_ADJUST;
                KEY_ADJUST: phase <= KEY_OFFSET;
                KEY_OFFSET: phase <= KEY_APPLY;
                VALUE_DIFFERENCE: phase <= BLEND_MULTIPLY;
                BLEND_MULTIPLY: phase <= BLEND_ADD;
                DECAY_SOFTPLUS: phase <= DECAY_OFFSET;
                DECAY_OFFSET: phase <= DECAY_EXPONENT;
                default: begin
                    result_q16 <= lookup ? activation_result : arithmetic_result;
                    phase <= EMIT;
                end
            endcase
        end
    end
endmodule
