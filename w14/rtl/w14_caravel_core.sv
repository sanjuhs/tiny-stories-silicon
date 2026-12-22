// Autonomous W14 inference core with physical ROM and SRAM boundaries.
module w14_caravel_core #(
    parameter bit PROFILE_10MHZ = 0
) (
    input  logic wb_clk_i, wb_rst_i,
    input  logic wbs_cyc_i, wbs_stb_i, wbs_we_i,
    input  logic [3:0] wbs_sel_i,
    input  logic [31:0] wbs_adr_i, wbs_dat_i,
    output logic wbs_ack_o,
    output logic [31:0] wbs_dat_o,
    output logic generation_error, story_busy,
    input  logic [98:0][31:0] bank_dout,
    output logic [98:0][11:0] bank_address,
    output logic [98:0] bank_start, bank_busy, bank_eval, bank_read,
    output logic mem_req_valid,
    input  logic mem_req_ready,
    output logic [12:0] mem_req_address,
    output logic mem_req_write,
    output logic [31:0] mem_req_data, mem_req_enable,
    input  logic mem_resp_valid,
    output logic mem_resp_ready,
    input  logic mem_resp_error,
    input  logic [31:0] mem_resp_data
);
    logic attention_reset, attention_start, attention_ready, attention_done_ready;
    logic attention_done /* verilator public_flat_rd */;
    logic attention_error /* verilator public_flat_rd */;
    logic [2:0] block_index /* verilator public_flat_rd */;
    logic [12:0] state_base;
    logic q5_state;
    logic attention_read_valid, attention_read_ready, attention_byte_valid, attention_byte_ready, attention_byte_error;
    logic [20:0] attention_read_address;
    logic [7:0] attention_byte;
    logic attention_mem_valid, attention_mem_ready, attention_mem_write;
    logic [12:0] attention_mem_address;
    logic [31:0] attention_mem_data, attention_mem_enable, attention_mem_resp_data;
    logic attention_mem_resp_valid, attention_mem_resp_ready, attention_mem_resp_error;
    logic [143:0] attention_normalizer_request;
    logic [57:0] attention_normalizer_response;
    logic attention_mix_start, attention_mix_commit, attention_mix_ready;
    logic attention_mix_done, attention_mix_error, attention_mix_done_ready;
    logic [2:0] attention_mix_index;
    logic [12:0] attention_mix_destination;
    logic [12:0] attention_mix_normalized_base;
    logic attention_mix_reuse_normalized;
    logic matrix_start, matrix_head_window, matrix_source_packed, matrix_ready, matrix_done, matrix_error, matrix_done_ready;
    logic [2:0] matrix_block;
    logic [3:0] matrix_index, matrix_head_index;
    logic [12:0] matrix_source, matrix_destination;
    logic [31:0] matrix_source_peak_q16;

    w14_caravel_datapath #(.PROFILE_10MHZ(PROFILE_10MHZ)) datapath (
        .wb_clk_i, .wb_rst_i, .wbs_cyc_i, .wbs_stb_i, .wbs_we_i, .wbs_sel_i, .wbs_adr_i, .wbs_dat_i,
        .wbs_ack_o, .wbs_dat_o, .generation_error, .story_busy,
        .attention_reset, .attention_start, .attention_done_ready, .attention_ready, .attention_done, .attention_error,
        .block_index, .state_base, .q5_state, .attention_read_valid, .attention_read_ready, .attention_read_address,
        .attention_byte_valid, .attention_byte_ready, .attention_byte, .attention_byte_error,
        .attention_mem_valid, .attention_mem_write, .attention_mem_ready, .attention_mem_address,
        .attention_mem_data, .attention_mem_enable, .attention_mem_resp_valid, .attention_mem_resp_ready,
        .attention_mem_resp_error, .attention_mem_resp_data,
        .attention_normalizer_request, .attention_normalizer_response,
        .attention_mix_start, .attention_mix_commit, .attention_mix_ready, .attention_mix_done, .attention_mix_error,
        .attention_mix_done_ready, .attention_mix_index, .attention_mix_destination,
        .attention_mix_normalized_base, .attention_mix_reuse_normalized,
        .matrix_start, .matrix_ready, .matrix_block, .matrix_index, .matrix_head_window, .matrix_head_index,
        .matrix_source, .matrix_destination, .matrix_source_packed, .matrix_source_peak_q16,
        .matrix_done, .matrix_error, .matrix_done_ready,
        .bank_dout, .bank_address, .bank_start, .bank_busy, .bank_eval, .bank_read,
        .mem_req_valid, .mem_req_ready, .mem_req_address, .mem_req_write, .mem_req_data, .mem_req_enable,
        .mem_resp_valid, .mem_resp_ready, .mem_resp_error, .mem_resp_data
    );

    w14_attention_pass attention (
        .clk(wb_clk_i), .reset(attention_reset), .start_valid(attention_start), .start_ready(attention_ready),
        .block_index, .state_base, .q5_state, .done_valid(attention_done), .done_error(attention_error),
        .done_ready(attention_done_ready),
        .mix_start(attention_mix_start), .mix_commit(attention_mix_commit), .mix_ready(attention_mix_ready),
        .mix_done(attention_mix_done), .mix_error(attention_mix_error), .mix_done_ready(attention_mix_done_ready),
        .mix_index(attention_mix_index), .mix_destination(attention_mix_destination),
        .mix_normalized_base(attention_mix_normalized_base), .mix_reuse_normalized(attention_mix_reuse_normalized),
        .matrix_start, .matrix_head_window, .matrix_source_packed, .matrix_ready, .matrix_done, .matrix_error, .matrix_done_ready,
        .matrix_block, .matrix_index, .matrix_head_index, .matrix_source, .matrix_destination, .matrix_source_peak_q16,
        .normalizer_request(attention_normalizer_request), .normalizer_response(attention_normalizer_response),
        .rom_req_valid(attention_read_valid), .rom_req_ready(attention_read_ready), .rom_address(attention_read_address),
        .rom_byte_valid(attention_byte_valid), .rom_byte_ready(attention_byte_ready), .rom_byte(attention_byte),
        .rom_byte_error(attention_byte_error),
        .mem_req_valid(attention_mem_valid), .mem_req_ready(attention_mem_ready), .mem_req_address(attention_mem_address),
        .mem_req_write(attention_mem_write), .mem_req_data(attention_mem_data), .mem_req_enable(attention_mem_enable),
        .mem_resp_valid(attention_mem_resp_valid), .mem_resp_ready(attention_mem_resp_ready),
        .mem_resp_error(attention_mem_resp_error), .mem_resp_data(attention_mem_resp_data)
    );
endmodule
