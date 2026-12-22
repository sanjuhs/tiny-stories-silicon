// Construct one WKV head's configuration vectors from the projected channels.
// A caller can share the scalar and L2 resources with other phases of the pass.
module w8_head_operand_builder (
    input  logic clk,
    input  logic reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic first_pass,
    input  logic apply_projection_gains,
    input  logic channel_valid,
    output logic channel_ready,
    output logic [3:0] channel_index,
    input  logic signed [31:0] receptance_q16,
    input  logic signed [31:0] decay_input_q16,
    input  logic signed [31:0] raw_key_q16,
    input  logic signed [31:0] key_norm_scale_q16,
    input  logic signed [31:0] key_adjust_scale_q16,
    input  logic signed [31:0] attention_gate_input_q16,
    input  logic signed [31:0] raw_value_q16,
    input  logic signed [31:0] value_gate_input_q16,
    input  logic signed [31:0] first_value_q16,
    input  logic signed [31:0] receptance_gain_q16,
    input  logic signed [31:0] key_gain_q16,
    input  logic signed [31:0] value_gain_q16,

    output logic config_valid,
    input  logic config_ready,
    output logic [2:0] config_vector,
    output logic [3:0] config_index,
    output logic signed [31:0] config_q16,
    output logic done_valid,
    input  logic done_ready,
    output logic done_error,
    output logic done_saturated,

    output logic math_start_valid,
    input  logic math_start_ready,
    output logic [3:0] math_operation,
    output logic signed [31:0] math_value_q16,
    output logic signed [31:0] math_coefficient_q16,
    output logic signed [31:0] math_auxiliary_q16,
    input  logic math_result_valid,
    output logic math_result_ready,
    input  logic signed [31:0] math_result_q16,
    input  logic math_saturated,

    output logic norm_start_valid,
    input  logic norm_start_ready,
    input  logic norm_read_valid,
    output logic norm_read_ready,
    input  logic [3:0] norm_read_index,
    output logic norm_value_valid,
    input  logic norm_value_ready,
    output logic signed [31:0] norm_value_q16,
    input  logic norm_output_valid,
    output logic norm_output_ready,
    input  logic [3:0] norm_output_index,
    input  logic signed [31:0] norm_output_q16,
    input  logic norm_done_valid,
    output logic norm_done_ready,
    input  logic norm_error,
    input  logic norm_saturated
);
    localparam logic [2:0] RECEPTANCE = 0, DECAY = 1, KEY = 2, VALUE = 3, NEGATIVE_KK = 4, GATED_KK = 5;
    typedef enum logic [3:0] {
        IDLE, LOAD_CHANNEL, EMIT, START_MATH, WAIT_MATH, START_NORM, NORMALIZING, DRAIN_NORM, DONE
    } phase_t;
    typedef enum logic [3:0] {KEY_PRENORM, ATTENTION_GATE, KEY_UPDATE, DECAY_TERM, VALUE_GATE,
                              VALUE_BLEND, NORMALIZED_GATE, RECEPTANCE_GAIN, KEY_GAIN, VALUE_GAIN} calculation_t;
    phase_t phase;
    calculation_t calculation;
    logic use_first_pass, use_gains, norm_active;
    logic norm_sample_pending;
    logic signed [31:0] keys [0:15];
    logic signed [31:0] gates [0:15];
    logic signed [31:0] decay_input, raw_key, key_norm_scale, key_adjust_scale;
    logic signed [31:0] attention_gate_input, raw_value, value_gate_input, first_value, value_gate, normalized_key;
    logic signed [31:0] raw_receptance, receptance_gain, key_gain, value_gain;

    assign start_ready = !reset && phase == IDLE;
    assign channel_ready = !reset && phase == LOAD_CHANNEL;
    assign config_valid = !reset && phase == EMIT;
    assign config_index = channel_index;
    assign done_valid = !reset && phase == DONE;
    assign math_start_valid = !reset && phase == START_MATH;
    assign math_result_ready = !reset && phase == WAIT_MATH;
    assign norm_start_valid = !reset && phase == START_NORM;
    assign norm_read_ready = !reset && norm_active && !norm_sample_pending;
    assign norm_value_valid = !reset && norm_sample_pending;
    assign norm_output_ready = !reset && phase == NORMALIZING;
    assign norm_done_ready = !reset && (phase == NORMALIZING || phase == DRAIN_NORM);

    always_comb begin
        math_operation = 0;
        math_value_q16 = raw_key;
        math_coefficient_q16 = key_norm_scale;
        math_auxiliary_q16 = 0;
        case (calculation)
            RECEPTANCE_GAIN: begin math_operation = 8; math_value_q16 = raw_receptance; math_coefficient_q16 = receptance_gain; end
            KEY_GAIN: begin math_operation = 8; math_coefficient_q16 = key_gain; end
            VALUE_GAIN: begin math_operation = 8; math_value_q16 = raw_value; math_coefficient_q16 = value_gain; end
            ATTENTION_GATE: begin math_operation = 4; math_value_q16 = attention_gate_input; end
            KEY_UPDATE: begin
                math_operation = 1;
                math_coefficient_q16 = key_adjust_scale;
                math_auxiliary_q16 = gates[channel_index];
            end
            DECAY_TERM: begin math_operation = 3; math_value_q16 = decay_input; end
            VALUE_GATE: begin math_operation = 4; math_value_q16 = value_gate_input; end
            VALUE_BLEND: begin
                math_operation = 2;
                math_value_q16 = raw_value;
                math_coefficient_q16 = value_gate;
                math_auxiliary_q16 = first_value;
            end
            NORMALIZED_GATE: begin
                math_operation = 6;
                math_value_q16 = normalized_key;
                math_coefficient_q16 = gates[channel_index];
            end
            default: begin end
        endcase
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            norm_sample_pending <= 0;
            norm_value_q16 <= 0;
        end else if (norm_read_valid && norm_read_ready) begin
            norm_sample_pending <= 1;
            norm_value_q16 <= keys[norm_read_index];
        end else if (norm_value_valid && norm_value_ready) begin
            norm_sample_pending <= 0;
        end
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            calculation <= KEY_PRENORM;
            use_first_pass <= 0;
            use_gains <= 0;
            norm_active <= 0;
            channel_index <= 0;
            config_vector <= 0;
            config_q16 <= 0;
            done_error <= 0;
            done_saturated <= 0;
            decay_input <= 0;
            raw_key <= 0;
            key_norm_scale <= 0;
            key_adjust_scale <= 0;
            attention_gate_input <= 0;
            raw_value <= 0;
            value_gate_input <= 0;
            first_value <= 0;
            value_gate <= 0;
            normalized_key <= 0;
            raw_receptance <= 0;
            receptance_gain <= 0;
            key_gain <= 0;
            value_gain <= 0;
        end else begin
            case (phase)
                IDLE: if (start_valid) begin
                    channel_index <= 0;
                    done_error <= 0;
                    done_saturated <= 0;
                    use_first_pass <= first_pass;
                    use_gains <= apply_projection_gains;
                    phase <= LOAD_CHANNEL;
                end
                LOAD_CHANNEL: if (channel_valid) begin
                    decay_input <= decay_input_q16;
                    raw_key <= raw_key_q16;
                    key_norm_scale <= key_norm_scale_q16;
                    key_adjust_scale <= key_adjust_scale_q16;
                    attention_gate_input <= attention_gate_input_q16;
                    raw_value <= raw_value_q16;
                    value_gate_input <= value_gate_input_q16;
                    first_value <= first_value_q16;
                    raw_receptance <= receptance_q16;
                    receptance_gain <= receptance_gain_q16;
                    key_gain <= key_gain_q16;
                    value_gain <= value_gain_q16;
                    config_vector <= RECEPTANCE;
                    config_q16 <= receptance_q16;
                    calculation <= RECEPTANCE_GAIN;
                    phase <= use_gains ? START_MATH : EMIT;
                end
                EMIT: if (config_ready) begin
                    case (config_vector)
                        RECEPTANCE: begin calculation <= use_gains ? KEY_GAIN : KEY_PRENORM; phase <= START_MATH; end
                        KEY: begin calculation <= DECAY_TERM; phase <= START_MATH; end
                        DECAY: begin
                            if (use_gains) begin calculation <= VALUE_GAIN; phase <= START_MATH; end
                            else if (use_first_pass) begin config_vector <= VALUE; config_q16 <= raw_value; end
                            else begin calculation <= VALUE_GATE; phase <= START_MATH; end
                        end
                        VALUE: begin
                            channel_index <= channel_index + 1'b1;
                            phase <= channel_index == 15 ? START_NORM : LOAD_CHANNEL;
                        end
                        NEGATIVE_KK: begin calculation <= NORMALIZED_GATE; phase <= START_MATH; end
                        GATED_KK: begin
                            channel_index <= channel_index + 1'b1;
                            phase <= channel_index == 15 ? DRAIN_NORM : NORMALIZING;
                        end
                        default: phase <= DONE;
                    endcase
                end
                START_MATH: if (math_start_ready) phase <= WAIT_MATH;
                WAIT_MATH: if (math_result_valid) begin
                    done_saturated <= done_saturated || math_saturated;
                    case (calculation)
                        RECEPTANCE_GAIN: begin
                            config_vector <= RECEPTANCE;
                            config_q16 <= math_result_q16;
                            phase <= EMIT;
                        end
                        KEY_GAIN: begin
                            raw_key <= math_result_q16;
                            calculation <= KEY_PRENORM;
                            phase <= START_MATH;
                        end
                        VALUE_GAIN: begin
                            raw_value <= math_result_q16;
                            if (use_first_pass) begin
                                config_vector <= VALUE;
                                config_q16 <= math_result_q16;
                                phase <= EMIT;
                            end else begin
                                calculation <= VALUE_GATE;
                                phase <= START_MATH;
                            end
                        end
                        KEY_PRENORM: begin
                            keys[channel_index] <= math_result_q16;
                            calculation <= ATTENTION_GATE;
                            phase <= START_MATH;
                        end
                        ATTENTION_GATE: begin
                            gates[channel_index] <= math_result_q16;
                            calculation <= KEY_UPDATE;
                            phase <= START_MATH;
                        end
                        VALUE_GATE: begin value_gate <= math_result_q16; calculation <= VALUE_BLEND; phase <= START_MATH; end
                        KEY_UPDATE, DECAY_TERM, VALUE_BLEND, NORMALIZED_GATE: begin
                            case (calculation)
                                KEY_UPDATE: config_vector <= KEY;
                                DECAY_TERM: config_vector <= DECAY;
                                VALUE_BLEND: config_vector <= VALUE;
                                default: config_vector <= GATED_KK;
                            endcase
                            config_q16 <= math_result_q16;
                            phase <= EMIT;
                        end
                        default: phase <= DONE;
                    endcase
                end
                START_NORM: if (norm_start_ready) begin norm_active <= 1; phase <= NORMALIZING; end
                NORMALIZING: begin
                    if (norm_done_valid) begin
                        norm_active <= 0;
                        done_error <= 1;
                        phase <= DONE;
                    end else if (norm_output_valid) begin
                        normalized_key <= norm_output_q16;
                        config_vector <= NEGATIVE_KK;
                        config_q16 <= -norm_output_q16;
                        done_error <= done_error || norm_output_index != channel_index;
                        phase <= EMIT;
                    end
                end
                DRAIN_NORM: if (norm_done_valid) begin
                    norm_active <= 0;
                    done_error <= done_error || norm_error;
                    done_saturated <= done_saturated || norm_saturated;
                    phase <= DONE;
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
