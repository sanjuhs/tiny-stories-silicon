// Convert the projected channels into the six SRAM planes consumed by
// w14_wkv_head_sram. The W14 directory pins the nonlinear table in raw99.
module w14_wkv_operand_stage #(
    parameter bit EXTERNAL_NORMALIZER = 0,
    parameter bit STORE_EFFECTIVE = 0,
    parameter logic [12:0] EFFECTIVE_BASE = 13'd6831
) (
    input  logic clk, reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic first_pass,
    input  logic [12:0] coefficient_base,
    input  logic channel_valid,
    output logic channel_ready,
    output logic [3:0] channel_index,
    input  logic signed [31:0] receptance_q16, decay_input_q16, raw_key_q16,
    input  logic signed [31:0] key_norm_scale_q16, key_adjust_scale_q16, attention_gate_input_q16,
    input  logic signed [31:0] raw_value_q16, value_gate_input_q16, first_value_q16,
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
    output logic [31:0] mem_req_data,
    input  logic mem_resp_valid,
    output logic mem_resp_ready,
    input  logic mem_resp_error
);
    typedef enum logic [1:0] {IDLE, BUILD, COMPLETE, FAILED} phase_t;
    phase_t phase;
    logic [12:0] destination;
    logic pending, write_effective;
    logic builder_ready, builder_done, builder_error, builder_saturated, builder_channel_ready;
    logic config_valid;
    logic [2:0] config_vector, write_plane;
    logic [1:0] effective_plane;
    logic [3:0] config_index;
    logic signed [31:0] config_q16;
    logic math_start_valid, math_start_ready, math_result_valid, math_result_ready, math_saturated;
    logic [3:0] math_operation;
    logic signed [31:0] math_value_q16, math_coefficient_q16, math_auxiliary_q16, math_result_q16;
    logic mul_valid, mul_ready, product_valid, product_ready;
    logic signed [31:0] mul_left, mul_right;
    logic signed [67:0] product;
    logic norm_start_valid, norm_start_ready, norm_read_valid, norm_read_ready;
    logic norm_value_valid, norm_value_ready, norm_output_valid, norm_output_ready;
    logic norm_done_valid, norm_done_ready, norm_error, norm_saturated;
    logic signed [31:0] norm_value_q16, norm_output_q16;
    logic [8:0] norm_read_index, norm_output_index;
    logic norm_read_affine;
    logic table_req, table_ready, table_word_valid, table_word_ready, table_word_error;
    logic [9:0] table_index;
    logic [31:0] table_word;
    wire cancel = reset || phase == FAILED;
    wire building = phase == BUILD;
    wire [13:0] coefficient_end = {1'b0, coefficient_base} + 14'd96;
    wire [13:0] effective_end = {1'b0, EFFECTIVE_BASE} + 14'd48;
    wire bad_map = coefficient_end > 14'd7168 || (STORE_EFFECTIVE &&
        (effective_end > 14'd7168 || ({1'b0, coefficient_base} < effective_end && {1'b0, EFFECTIVE_BASE} < coefficient_end)));
    wire take_mem = pending && mem_resp_valid && mem_resp_ready;
    wire table_failed = table_word_valid && table_word_ready && table_word_error;
    wire mirror_result = STORE_EFFECTIVE && (config_vector == 0 || config_vector == 2 || config_vector == 3);
    wire retire_result = take_mem && (!mirror_result || write_effective || mem_resp_error);

    assign start_ready = !reset && phase == IDLE && builder_ready;
    assign channel_ready = !reset && building && builder_channel_ready;
    assign done_valid = !reset && (phase == COMPLETE || phase == FAILED);
    assign done_error = phase == FAILED;
    assign mem_req_valid = !reset && building && config_valid && !pending;
    assign mem_req_address = write_effective ? EFFECTIVE_BASE + {7'd0, effective_plane, config_index} :
                             destination + {6'b0, write_plane, config_index};
    assign mem_req_data = config_q16;
    assign mem_resp_ready = !reset && building && pending;
    // The operand builder emits R, W, K, V, -KK, A*KK.
    // W14 stores the value plane last.
    assign write_plane = config_vector == 3 ? 3'd5 :
                         config_vector >= 4 ? config_vector - 1'b1 : config_vector;
    assign effective_plane = config_vector == 3 ? 2'd2 : config_vector == 2 ? 2'd1 : 2'd0;

    w8_head_operand_builder builder (
        .clk, .reset(cancel), .start_valid(start_valid && start_ready && !bad_map), .start_ready(builder_ready),
        .first_pass, .apply_projection_gains(1'b0), .channel_valid(channel_valid && building),
        .channel_ready(builder_channel_ready), .channel_index, .receptance_q16, .decay_input_q16,
        .raw_key_q16, .key_norm_scale_q16, .key_adjust_scale_q16, .attention_gate_input_q16,
        .raw_value_q16, .value_gate_input_q16, .first_value_q16,
        .receptance_gain_q16(32'sd0), .key_gain_q16(32'sd0), .value_gain_q16(32'sd0),
        .config_valid, .config_ready(retire_result), .config_vector, .config_index, .config_q16,
        .done_valid(builder_done), .done_ready(building), .done_error(builder_error), .done_saturated(builder_saturated),
        .math_start_valid, .math_start_ready, .math_operation, .math_value_q16, .math_coefficient_q16,
        .math_auxiliary_q16, .math_result_valid, .math_result_ready, .math_result_q16, .math_saturated,
        .norm_start_valid, .norm_start_ready, .norm_read_valid, .norm_read_ready,
        .norm_read_index(norm_read_index[3:0]), .norm_value_valid, .norm_value_ready, .norm_value_q16,
        .norm_output_valid, .norm_output_ready, .norm_output_index(norm_output_index[3:0]), .norm_output_q16,
        .norm_done_valid, .norm_done_ready, .norm_error, .norm_saturated
    );

    if (EXTERNAL_NORMALIZER) begin : shared_normalizer
        assign normalizer_request = {cancel, norm_start_valid, 1'b0, 9'd16, 32'd0, norm_read_ready,
                                    norm_value_valid, norm_value_q16, 32'sd0, 32'sd0, norm_output_ready, norm_done_ready};
        assign {norm_start_ready, norm_read_valid, norm_read_index, norm_read_affine,
                norm_value_ready, norm_output_valid, norm_output_index, norm_output_q16,
                norm_done_valid, norm_error, norm_saturated} = normalizer_response;
    end else begin : local_normalizer
        assign normalizer_request = '0;
        w8_vector_norm key_norm (
            .clk, .reset(cancel), .start_valid(norm_start_valid), .start_ready(norm_start_ready), .centered_affine(1'b0),
            .vector_length(9'd16), .epsilon_q32(32'd0), .read_valid(norm_read_valid), .read_ready(norm_read_ready),
            .read_index(norm_read_index), .read_affine(norm_read_affine), .value_valid(norm_value_valid),
            .value_ready(norm_value_ready), .value_q16(norm_value_q16), .gamma_q16(32'sd0), .beta_q16(32'sd0),
            .output_valid(norm_output_valid), .output_ready(norm_output_ready), .output_index(norm_output_index),
            .output_q16(norm_output_q16), .done_valid(norm_done_valid), .done_ready(norm_done_ready),
            .done_error(norm_error), .saturated(norm_saturated)
        );
    end

    w8_attention_vector_math math (
        .clk, .reset(cancel), .start_valid(math_start_valid), .start_ready(math_start_ready), .operation(math_operation),
        .value_q16(math_value_q16), .coefficient_q16(math_coefficient_q16), .auxiliary_q16(math_auxiliary_q16),
        .result_valid(math_result_valid), .result_ready(math_result_ready), .result_q16(math_result_q16),
        .saturated(math_saturated), .mul_valid, .mul_ready, .mul_left, .mul_right,
        .product_valid, .product_ready, .product,
        .table_req_valid(table_req), .table_req_ready(table_ready), .table_word_address(table_index),
        .table_resp_valid(table_word_valid && !table_word_error), .table_resp_ready(table_word_ready),
        .table_word_q16(table_word)
    );

    w8_wide_projection_dot scalar_multiply (
        .clk, .reset(cancel), .operand_valid(mul_valid), .operand_ready(mul_ready), .operand_last(1'b1),
        .left(mul_left), .right(mul_right), .result_valid(product_valid), .result_ready(product_ready), .result(product)
    );

    w8_rom_word_reader #(.ADDR_BITS(21)) table_reader (
        .clk, .reset(cancel), .req_valid(table_req), .req_ready(table_ready),
        .table_base(21'd1537612), .word_index(table_index),
        .word_valid(table_word_valid), .word_ready(table_word_ready), .word_data(table_word), .word_error(table_word_error),
        .rom_req_valid, .rom_req_ready, .rom_address, .rom_byte_valid, .rom_byte_ready, .rom_byte, .rom_byte_error
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            pending <= 0;
            write_effective <= 0;
        end else begin
            if (mem_req_valid && mem_req_ready) pending <= 1;
            else if (take_mem) pending <= 0;
            if (take_mem) write_effective <= mirror_result && !retire_result;
            case (phase)
                IDLE: if (start_valid && start_ready) begin
                    destination <= coefficient_base;
                    phase <= bad_map ? FAILED : BUILD;
                end
                BUILD: if (table_failed || (take_mem && mem_resp_error)) phase <= FAILED;
                       else if (builder_done) phase <= builder_error || builder_saturated ? FAILED : COMPLETE;
                COMPLETE, FAILED: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
