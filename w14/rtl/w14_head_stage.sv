// Normalize the final residual and stream calibrated vocabulary logits.
module w14_head_stage #(
    parameter bit EXTERNAL_NORMALIZER = 0
) (
    input  logic clk, reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic [12:0] residual_base, normalized_base,
    output logic done_valid, done_error,
    input  logic done_ready,

    output logic select_valid, select_bulk,
    input  logic select_ready,
    output logic head_start_valid, head_start_rank,
    input  logic head_start_ready, head_error,
    input  logic [3:0] head_operand_index,
    output logic [15:0][7:0] head_activation,
    output logic [31:0] head_peak_q16,
    input  logic head_result_valid, head_result_saturated,
    output logic head_result_ready,
    input  logic signed [31:0] head_result_q16,
    output logic logit_valid,
    input  logic logit_ready,
    output logic [11:0] logit_token,
    output logic signed [31:0] logit_q16,
    output logic logit_last,

    output logic rom_req_valid,
    input  logic rom_req_ready,
    output logic [20:0] rom_address,
    input  logic rom_byte_valid,
    output logic rom_byte_ready,
    input  logic [7:0] rom_byte,
    input  logic rom_byte_error,
    output logic mem_req_valid,
    input  logic mem_req_ready,
    output logic [12:0] mem_req_address,
    output logic mem_req_write,
    output logic [31:0] mem_req_data,
    input  logic mem_resp_valid,
    output logic mem_resp_ready,
    input  logic mem_resp_error,
    input  logic [31:0] mem_resp_data,
    output logic [143:0] normalizer_request,
    input  logic [57:0] normalizer_response,
    output logic [61:0] pack_request,
    input  logic [2:0] pack_status,
    input  logic [15:0][7:0] pack_activation,
    input  logic [31:0] pack_peak
);
    typedef enum logic [2:0] {IDLE, START_NORM, NORMALIZE, START_HEAD, HEAD, DONE} phase_t;
    phase_t phase;
    logic [12:0] saved_residual, saved_normalized;
    logic norm_ready, norm_done, norm_error, norm_saturated;
    logic head_ready, head_done, head_failed;
    logic norm_mem_valid, norm_mem_write, norm_mem_response;
    logic [12:0] norm_mem_addr;
    logic [31:0] norm_mem_data;
    logic [17:0] local_rom_address;
    logic raw_valid, raw_ready, raw_last, logit_saturated;
    logic [11:0] raw_token;
    logic signed [31:0] raw_q16;
    logic calibration_pending, calibration_error;
    wire norm_active = phase == NORMALIZE;
    wire head_active = phase == HEAD;
    wire calibration_accept = raw_valid && raw_ready;
    wire calibration_retire = logit_valid && logit_ready;

    assign start_ready = !reset && phase == IDLE;
    assign done_valid = !reset && phase == DONE;
    assign rom_address = 21'd284328 + {3'b0, local_rom_address};
    assign mem_req_valid = norm_active && norm_mem_valid;
    assign mem_req_address = norm_mem_addr;
    assign mem_req_write = norm_active && norm_mem_write;
    assign mem_req_data = norm_mem_data;
    assign mem_resp_ready = norm_active && norm_mem_response;

    w8_layer_norm_sram #(.SRAM_BANKS(7), .EXTERNAL_NORMALIZER(EXTERNAL_NORMALIZER)) normalize (
        .clk, .reset, .start_valid(phase == START_NORM), .start_ready(norm_ready),
        .centered_affine(1'b1), .vector_length(9'd256), .epsilon_q32(32'd42950),
        .src_base(saved_residual), .dst_base(saved_normalized),
        .gamma_scale_base(18'd772), .beta_scale_base(18'd1030),
        .gamma_value_base(18'd516), .beta_value_base(18'd774),
        .done_valid(norm_done), .done_ready(norm_active), .done_error(norm_error), .done_saturated(norm_saturated),
        .mem_req_valid(norm_mem_valid), .mem_req_ready(norm_active && mem_req_ready), .mem_addr(norm_mem_addr),
        .mem_write(norm_mem_write), .mem_write_data(norm_mem_data), .mem_resp_valid(norm_active && mem_resp_valid),
        .mem_resp_ready(norm_mem_response), .mem_resp_error, .mem_read_data(mem_resp_data),
        .rom_req_valid, .rom_req_ready, .rom_address(local_rom_address), .rom_byte_valid, .rom_byte_ready,
        .rom_byte, .rom_byte_error, .normalizer_request, .normalizer_response
    );

    w14_head_sram_client head (
        .clk, .reset, .start_valid(phase == START_HEAD), .start_ready(head_ready), .normalized_base(saved_normalized),
        .select_valid, .select_bulk, .select_ready, .head_start_valid, .head_start_rank, .head_start_ready,
        .head_error, .head_operand_index, .head_activation, .head_peak_q16,
        .head_result_valid, .head_result_saturated, .head_result_ready, .head_result_q16,
        .logit_valid(raw_valid), .logit_ready(raw_ready), .logit_token(raw_token), .logit_q16(raw_q16), .logit_last(raw_last),
        .done_valid(head_done), .done_error(head_failed), .done_ready(head_active && !calibration_pending),
        .pack_request, .pack_status, .pack_activation, .pack_peak
    );

    w14_q2_logit_calibration calibrate (
        .clk, .reset, .in_valid(raw_valid), .in_ready(raw_ready), .in_token(raw_token), .in_logit_q16(raw_q16),
        .in_last(raw_last), .out_valid(logit_valid), .out_ready(logit_ready), .out_token(logit_token),
        .out_logit_q16(logit_q16), .out_last(logit_last), .saturated(logit_saturated)
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            done_error <= 0;
            calibration_pending <= 0;
            calibration_error <= 0;
        end else begin
            if (calibration_accept) calibration_pending <= 1;
            else if (calibration_retire) calibration_pending <= 0;
            if (calibration_retire && logit_saturated) calibration_error <= 1;
            case (phase)
                IDLE: if (start_valid) begin
                    saved_residual <= residual_base;
                    saved_normalized <= normalized_base;
                    calibration_error <= 0;
                    done_error <= 0;
                    phase <= START_NORM;
                end
                START_NORM: if (norm_ready) phase <= NORMALIZE;
                NORMALIZE: if (norm_done) begin
                    done_error <= norm_error || norm_saturated;
                    phase <= norm_error || norm_saturated ? DONE : START_HEAD;
                end
                START_HEAD: if (head_ready) phase <= HEAD;
                HEAD: if (head_done && !calibration_pending) begin
                    done_error <= head_failed || calibration_error;
                    phase <= DONE;
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
