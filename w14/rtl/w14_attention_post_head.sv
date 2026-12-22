// Apply the frozen per-head group norm, RWKV bonus and G2 gate.
module w14_attention_post_head #(
    parameter bit EXTERNAL_NORMALIZER = 0,
    parameter int EFFECTIVE_BASE = 6831
) (
    input  logic clk, reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic [2:0] block_index,
    input  logic [3:0] head_index,
    input  logic [12:0] raw_base, parameter_base, g2_base,
    output logic result_valid,
    input  logic result_ready,
    output logic [3:0] result_index,
    output logic signed [31:0] result_q16,
    output logic done_valid, done_error,
    input  logic done_ready,
    output logic [143:0] normalizer_request,
    input  logic [57:0] normalizer_response,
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
    input  logic [31:0] mem_resp_data
);
    logic post_ready, post_done, post_error, post_saturated, invalid_block;
    logic norm_cancel, norm_start, norm_ready, norm_centered, norm_read, norm_read_ready, norm_affine;
    logic norm_value, norm_value_ready, norm_output, norm_output_ready, norm_done, norm_done_ready;
    logic norm_error, norm_saturated;
    logic [8:0] norm_length, norm_read_index, norm_output_index;
    logic [31:0] norm_epsilon;
    logic signed [31:0] norm_q16, norm_gamma, norm_beta, norm_result, gated;
    logic [17:0] local_rom_address;
    logic [2:0][17:0] scales, values;
    logic mul_valid, mul_ready, product_valid, product_ready;
    logic signed [31:0] mul_left, mul_right;
    logic signed [67:0] product;
    wire [17:0] block_vectors = 18'(block_index) * 18'd4902;
    assign values[0] = block_vectors + 18'd4128;
    assign values[1] = block_vectors + 18'd4386;
    assign values[2] = block_vectors + 18'd3870;
    for (genvar field = 0; field < 3; field++) begin : parameter_scale
        assign scales[field] = values[field] + 18'd256;
    end

    assign start_ready = !reset && !invalid_block && post_ready;
    assign done_valid = !reset && (invalid_block || post_done);
    assign done_error = invalid_block || post_error || post_saturated;
    assign rom_address = 21'd1478778 + {3'd0, local_rom_address};
    w8_q16_transport boundary (.value(gated), .transported(result_q16));

    w8_post_wkv_stored_head #(.SRAM_BANKS(7), .R_BASE(EFFECTIVE_BASE),
        .K_BASE(EFFECTIVE_BASE + 16), .V_BASE(EFFECTIVE_BASE + 32)) post (
        .clk, .reset, .start_valid(start_valid && start_ready && block_index < 6), .start_ready(post_ready),
        .head_index({1'b0, head_index}), .raw_base, .parameter_base, .g2_base, .rom_scale_bases(scales),
        .rom_value_bases(values), .done_valid(post_done), .done_ready(done_ready && !invalid_block),
        .done_error(post_error), .saturated(post_saturated),
        .norm_cancel, .norm_start_valid(norm_start), .norm_start_ready(norm_ready),
        .norm_centered_affine(norm_centered), .norm_length, .norm_epsilon_q32(norm_epsilon),
        .norm_read_valid(norm_read), .norm_read_ready, .norm_read_index, .norm_read_affine(norm_affine),
        .norm_value_valid(norm_value), .norm_value_ready, .norm_value_q16(norm_q16),
        .norm_gamma_q16(norm_gamma), .norm_beta_q16(norm_beta), .norm_output_valid(norm_output),
        .norm_output_ready, .norm_output_index, .norm_output_q16(norm_result), .norm_done_valid(norm_done),
        .norm_done_ready, .norm_done_error(norm_error), .norm_saturated,
        .channel_index(result_index), .result_valid, .result_ready, .result_q16(gated),
        .rom_valid(rom_req_valid), .rom_ready(rom_req_ready), .rom_address(local_rom_address),
        .rom_byte_valid, .rom_byte_ready, .rom_byte, .rom_error(rom_byte_error),
        .mem_req_valid, .mem_req_ready, .mem_addr(mem_req_address), .mem_write(mem_req_write),
        .mem_write_data(mem_req_data), .mem_resp_valid, .mem_resp_ready, .mem_resp_error, .mem_read_data(mem_resp_data),
        .mul_valid, .mul_ready, .mul_left, .mul_right, .product_valid, .product_ready, .product
    );

    if (EXTERNAL_NORMALIZER) begin : shared
        assign normalizer_request = {reset || norm_cancel, norm_start, norm_centered, norm_length, norm_epsilon,
            norm_read_ready, norm_value, norm_q16, norm_gamma, norm_beta, norm_output_ready, norm_done_ready};
        assign {norm_ready, norm_read, norm_read_index, norm_affine, norm_value_ready, norm_output,
                norm_output_index, norm_result, norm_done, norm_error, norm_saturated} = normalizer_response;
    end else begin : local_norm
        assign normalizer_request = '0;
        w8_vector_norm normalize (
            .clk, .reset(reset || norm_cancel), .start_valid(norm_start), .start_ready(norm_ready),
            .centered_affine(norm_centered), .vector_length(norm_length), .epsilon_q32(norm_epsilon),
            .read_valid(norm_read), .read_ready(norm_read_ready), .read_index(norm_read_index), .read_affine(norm_affine),
            .value_valid(norm_value), .value_ready(norm_value_ready), .value_q16(norm_q16),
            .gamma_q16(norm_gamma), .beta_q16(norm_beta),
            .output_valid(norm_output), .output_ready(norm_output_ready), .output_index(norm_output_index),
            .output_q16(norm_result), .done_valid(norm_done), .done_ready(norm_done_ready),
            .done_error(norm_error), .saturated(norm_saturated)
        );
    end

    w8_wide_projection_dot multiply (
        .clk, .reset(reset || norm_cancel), .operand_valid(mul_valid), .operand_ready(mul_ready), .operand_last(1'b1),
        .left(mul_left), .right(mul_right), .result_valid(product_valid), .result_ready(product_ready), .result(product)
    );

    always_ff @(posedge clk) begin
        if (reset) invalid_block <= 0;
        else if (start_valid && start_ready && block_index >= 6) invalid_block <= 1;
        else if (done_ready) invalid_block <= 0;
    end
endmodule
