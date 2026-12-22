// One 16-channel head. Reuse the shared vector normalizer before the bonus/gate scan.
// The caller services indexed raw-WKV and affine reads at the normalizer's own ports.
module w8_post_wkv_head (
    input  logic clk,
    input  logic reset,
    input  logic start_valid,
    output logic start_ready,
    output logic norm_start_valid,
    input  logic norm_start_ready,
    output logic norm_centered_affine,
    output logic [8:0] norm_length,
    output logic [31:0] norm_epsilon_q32,
    input  logic norm_output_valid,
    output logic norm_output_ready,
    input  logic [8:0] norm_output_index,
    input  logic signed [31:0] norm_output_q16,
    input  logic norm_done_valid,
    output logic norm_done_ready,
    input  logic norm_done_error,
    input  logic norm_saturated,
    input  logic channel_valid,
    output logic channel_ready,
    output logic apply_phase,
    output logic [3:0] channel_index,
    input  logic signed [31:0] receptance_q16,
    input  logic signed [31:0] key_q16,
    input  logic signed [31:0] bonus_weight_q16,
    input  logic signed [31:0] value_q16,
    input  logic signed [31:0] output_gate_q16,
    output logic result_valid,
    input  logic result_ready,
    output logic signed [31:0] result_q16,
    output logic done_valid,
    input  logic done_ready,
    output logic done_error,
    output logic saturated,
    output logic mul_valid,
    input  logic mul_ready,
    output logic signed [31:0] mul_left,
    output logic signed [31:0] mul_right,
    input  logic product_valid,
    output logic product_ready,
    input  logic signed [67:0] product
);
    typedef enum logic [2:0] {IDLE, START_NORM, NORMALIZE, START_BLEND, BLEND, DONE} phase_t;
    phase_t phase;
    logic signed [31:0] normalized [0:15];
    logic [4:0] normalized_count;
    logic blend_start_ready, blend_channel_ready, blend_result_valid, blend_done_valid, blend_saturated;
    wire capturing = norm_output_valid && norm_output_ready;
    wire index_error = normalized_count >= 16 || norm_output_index != {4'b0, normalized_count};

    assign start_ready = !reset && phase == IDLE;
    assign norm_start_valid = !reset && phase == START_NORM;
    assign norm_centered_affine = 1'b1;
    assign norm_length = 9'd16;
    assign norm_epsilon_q32 = 32'd2748779; // round(0.00064 * 2**32)
    assign norm_output_ready = !reset && phase == NORMALIZE;
    assign norm_done_ready = !reset && phase == NORMALIZE;
    assign channel_ready = phase == BLEND && blend_channel_ready;
    assign result_valid = phase == BLEND && blend_result_valid;
    assign done_valid = !reset && phase == DONE;

    w8_wkv_output_blend blend (
        .clk, .reset, .start_valid(phase == START_BLEND), .start_ready(blend_start_ready),
        .channel_valid(channel_valid && channel_ready), .channel_ready(blend_channel_ready),
        .apply_phase, .channel_index, .receptance_q16, .key_q16, .bonus_weight_q16,
        .norm_q16(normalized[channel_index]), .value_q16, .output_gate_q16,
        .result_valid(blend_result_valid), .result_ready(result_ready && phase == BLEND), .result_q16,
        .done_valid(blend_done_valid), .done_ready(phase == BLEND), .saturated(blend_saturated),
        .mul_valid, .mul_ready, .mul_left, .mul_right, .product_valid, .product_ready, .product
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            normalized_count <= 0;
            done_error <= 0;
            saturated <= 0;
        end else begin
            case (phase)
                IDLE: if (start_valid) begin
                    normalized_count <= 0;
                    done_error <= 0;
                    saturated <= 0;
                    phase <= START_NORM;
                end
                START_NORM: if (norm_start_ready) phase <= NORMALIZE;
                NORMALIZE: begin
                    if (capturing) begin
                        if (index_error) done_error <= 1;
                        else begin
                            normalized[norm_output_index[3:0]] <= norm_output_q16;
                            normalized_count <= normalized_count + 1'b1;
                        end
                    end
                    if (norm_done_valid) begin
                        saturated <= norm_saturated;
                        if (norm_done_error || done_error || (capturing && index_error) ||
                            normalized_count + 5'(capturing) != 16) begin
                            done_error <= 1;
                            phase <= DONE;
                        end else phase <= START_BLEND;
                    end
                end
                START_BLEND: if (blend_start_ready) phase <= BLEND;
                BLEND: if (blend_done_valid) begin
                    saturated <= saturated || blend_saturated;
                    phase <= DONE;
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
