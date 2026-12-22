// Connect Wishbone inference, embedding, FFN and logits to a single raw99
// memory fabric. The attention controller supplies both pass stages and
// uses these same memories and projection engines.
module w14_caravel_datapath #(
    parameter bit PROFILE_10MHZ = 0,
    parameter logic [12:0] RESIDUAL_BASE = 13'd5511,
    parameter logic [12:0] VECTOR_BASE = 13'd5831
) (
    input  logic wb_clk_i, wb_rst_i,
    input  logic wbs_cyc_i, wbs_stb_i, wbs_we_i,
    input  logic [3:0] wbs_sel_i,
    input  logic [31:0] wbs_adr_i, wbs_dat_i,
    output logic wbs_ack_o,
    output logic [31:0] wbs_dat_o,
    output logic generation_error, story_busy,

    output logic attention_reset, attention_start, attention_done_ready,
    input  logic attention_ready, attention_done, attention_error,
    output logic [2:0] block_index,
    output logic [12:0] state_base,
    output logic q5_state,
    input  logic attention_read_valid,
    output logic attention_read_ready,
    input  logic [20:0] attention_read_address,
    output logic attention_byte_valid,
    input  logic attention_byte_ready,
    output logic [7:0] attention_byte,
    output logic attention_byte_error,
    input  logic attention_mem_valid, attention_mem_write,
    output logic attention_mem_ready,
    input  logic [12:0] attention_mem_address,
    input  logic [31:0] attention_mem_data, attention_mem_enable,
    output logic attention_mem_resp_valid,
    input  logic attention_mem_resp_ready,
    output logic attention_mem_resp_error,
    output logic [31:0] attention_mem_resp_data,
    input  logic [143:0] attention_normalizer_request,
    output logic [57:0] attention_normalizer_response,
    input  logic attention_mix_start, attention_mix_commit,
    output logic attention_mix_ready, attention_mix_done, attention_mix_error,
    input  logic attention_mix_done_ready,
    input  logic [2:0] attention_mix_index,
    input  logic [12:0] attention_mix_destination,
    input  logic [12:0] attention_mix_normalized_base,
    input  logic attention_mix_reuse_normalized,

    input  logic matrix_start,
    output logic matrix_ready,
    input  logic [2:0] matrix_block,
    input  logic [3:0] matrix_index,
    input  logic matrix_head_window,
    input  logic [3:0] matrix_head_index,
    input  logic [12:0] matrix_source, matrix_destination,
    input  logic matrix_source_packed,
    input  logic [31:0] matrix_source_peak_q16,
    output logic matrix_done, matrix_error,
    input  logic matrix_done_ready,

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
    wire clk = wb_clk_i;
    // Soft cancellation is drained by the story controller. Keep memory
    // ownership until every client retires through its normal handshake.
    wire reset = wb_rst_i;
    logic command_valid, command_ready, command_q5;
    logic [1:0] command_operation;
    logic [3:0] command_pass;
    logic [11:0] command_token;
    logic [11:0] token_id /* verilator public_flat_rd */;
    logic [14:0] command_state_base;
    logic command_done_valid, command_done_ready, command_done_error;
    logic [3:0] stage_start /* verilator public_flat_rd */;
    logic [3:0] stage_ready /* verilator public_flat_rd */;
    logic [3:0] stage_done, stage_error, stage_done_ready;
    logic logit_valid /* verilator public_flat_rd */;
    logic logit_ready /* verilator public_flat_rd */;
    logic logit_last /* verilator public_flat_rd */;
    logic [11:0] logit_token /* verilator public_flat_rd */;
    logic signed [31:0] logit_q16 /* verilator public_flat_rd */;
    logic [14:0] policy_address;

    // Byte ROM clients are story, embedding norm, head norm, attention, FFN prep and matrix directory.
    logic [5:0] rom_request, rom_ready, byte_valid, byte_ready;
    logic [5:0][20:0] rom_addr;
    logic [7:0] rom_byte;
    logic rom_error;
    logic [98:0] embed_want, embed_credit, embed_start, embed_valid;
    logic [98:0][11:0] embed_addr;
    logic aux_claim, aux_idle;
    logic [98:0] aux_want, aux_credit, aux_start, aux_valid;
    logic [98:0][11:0] aux_addr;
    logic [98:0][31:0] aux_word;

    // SRAM clients are FFN, story, embedding, head, matrix, attention, FFN prep and vector packing.
    logic [7:1] mem_request;
    logic backend_mem_request;
    logic [7:0] mem_ready, mem_write, response, response_ready;
    logic [7:0][12:0] address;
    logic [7:0][31:0] write_data, write_enable;
    logic common_mem_error, external_epoch_req, epoch_granted;
    logic [31:0] common_mem_data;
    logic select_valid, select_bulk, select_ready, head_select_valid, head_select_bulk;
    logic select_boot_bulk;
    logic head_start, head_start_rank, head_ready, head_error, head_result_valid, head_result_ready, head_saturated;
    logic [3:0] head_index;
    logic [15:0][7:0] head_activation, projection_activation;
    logic [31:0] head_peak, projection_peak;
    logic signed [31:0] head_result, projection_result;
    logic projection_start, projection_abort, projection_huffman, projection_start_ready;
    logic [2:0] projection_shape;
    logic projection_head_window;
    logic [3:0] projection_head_index;
    logic [20:0] projection_payload, projection_scales, projection_lengths, projection_offsets, projection_size;
    logic projection_activation_valid, projection_activation_ready;
    logic projection_result_valid, projection_result_saturated, projection_result_ready;
    logic [10:0] projection_result_row;
    logic projection_done, projection_error, projection_done_ready;
    logic [3:0][143:0] norm_requests;
    logic [3:0][57:0] norm_responses;
    logic [2:0][61:0] pack_requests;
    logic [2:0][2:0] pack_status;
    logic [15:0][7:0] pack_activation;
    logic [31:0] pack_peak;
    typedef enum logic [2:0] {FFN_IDLE, PREPARE_FFN, START_FFN, RUN_FFN, FFN_FAILED} ffn_phase_t;
    ffn_phase_t ffn_phase;
    logic prepare_ready, prepare_error, backend_ffn_ready, backend_ffn_done, backend_ffn_error;
    logic prepare_done /* verilator public_flat_rd */;
    logic attention_running, attention_mixing;
    wire start_attention_mix = attention_mix_start && attention_mix_ready;
    typedef enum logic [2:0] {MATRIX_IDLE, READ_MATRIX_DESC, ISSUE_MATRIX, RUN_MATRIX, MATRIX_FAILED} matrix_phase_t;
    matrix_phase_t matrix_phase;
    logic descriptor_ready, descriptor_done, descriptor_error, descriptor_huffman;
    logic descriptor_validated;
    logic [2:0] descriptor_shape;
    logic [20:0] descriptor_payload, descriptor_scales, descriptor_lengths, descriptor_offsets, descriptor_size;
    logic saved_matrix_window, matrix_client_ready, matrix_client_done, matrix_client_error;
    logic [3:0] saved_matrix_head;
    logic [12:0] saved_matrix_source, saved_matrix_destination;
    logic saved_matrix_packed;
    logic [31:0] saved_matrix_peak;

    assign attention_reset = reset;
    assign attention_start = stage_start[1];
    wire attention_drained = !attention_mixing && matrix_phase == MATRIX_IDLE;
    assign attention_done_ready = stage_done_ready[1] && attention_drained;
    assign stage_ready[1] = attention_ready;
    assign stage_done[1] = attention_done && attention_drained;
    assign stage_error[1] = attention_error;
    assign rom_request[3] = attention_read_valid;
    assign rom_addr[3] = attention_read_address;
    assign byte_ready[3] = attention_byte_ready;
    assign attention_read_ready = rom_ready[3];
    assign attention_byte_valid = byte_valid[3];
    assign attention_byte = rom_byte;
    assign attention_byte_error = rom_error;

    assign address[1] = policy_address[12:0];
    assign mem_request[5] = attention_mem_valid;
    assign mem_write[5] = attention_mem_write;
    assign address[5] = attention_mem_address;
    assign write_data[5] = attention_mem_data;
    assign write_enable[5] = attention_mem_enable;
    assign response_ready[5] = attention_mem_resp_ready;
    assign attention_mem_ready = mem_ready[5];
    assign attention_mem_resp_valid = response[5];
    assign attention_mem_resp_error = common_mem_error;
    assign attention_mem_resp_data = common_mem_data;
    assign write_enable[0] = '1;
    assign write_enable[4:2] = '1;
    assign mem_write[7] = 0;
    assign write_data[7] = '0;
    assign write_enable[7] = '1;
    assign norm_requests[3] = attention_normalizer_request;
    assign attention_normalizer_response = norm_responses[3];
    assign select_valid = select_boot_bulk || head_select_valid;
    assign select_bulk = select_boot_bulk || head_select_bulk;

    always_ff @(posedge clk) begin
        if (reset) select_boot_bulk <= 1;
        else if (select_boot_bulk && select_ready) select_boot_bulk <= 0;
    end

    assign attention_mix_ready = attention_running && !attention_mixing && ffn_phase == FFN_IDLE && prepare_ready;
    assign attention_mix_done = attention_mixing && prepare_done;
    assign attention_mix_error = attention_mix_done && prepare_error;
    always_ff @(posedge clk) begin
        if (reset) begin
            attention_running <= 0;
            attention_mixing <= 0;
        end else begin
            if (attention_start && attention_ready) attention_running <= 1;
            else if (attention_done && attention_done_ready) attention_running <= 0;
            if (start_attention_mix) attention_mixing <= 1;
            else if (attention_mix_done && attention_mix_done_ready) attention_mixing <= 0;
        end
    end

    assign stage_ready[2] = ffn_phase == FFN_IDLE && prepare_ready;
    assign stage_done[2] = ffn_phase == FFN_FAILED || (ffn_phase == RUN_FFN && backend_ffn_done);
    assign stage_error[2] = ffn_phase == FFN_FAILED || (ffn_phase == RUN_FFN && backend_ffn_error);
    always_ff @(posedge clk) begin
        if (reset) ffn_phase <= FFN_IDLE;
        else begin
            case (ffn_phase)
                FFN_IDLE: if (stage_start[2] && stage_ready[2]) ffn_phase <= PREPARE_FFN;
                PREPARE_FFN: if (prepare_done) ffn_phase <= prepare_error ? FFN_FAILED : START_FFN;
                START_FFN: if (backend_ffn_ready) ffn_phase <= RUN_FFN;
                RUN_FFN, FFN_FAILED: if (stage_done[2] && stage_done_ready[2]) ffn_phase <= FFN_IDLE;
                default: ffn_phase <= FFN_IDLE;
            endcase
        end
    end

    assign matrix_ready = matrix_phase == MATRIX_IDLE && descriptor_ready;
    assign matrix_done = matrix_phase == MATRIX_FAILED || (matrix_phase == RUN_MATRIX && matrix_client_done);
    assign matrix_error = matrix_phase == MATRIX_FAILED || (matrix_phase == RUN_MATRIX && matrix_client_error);
    assign descriptor_validated = matrix_phase == ISSUE_MATRIX && matrix_client_ready;

    always_ff @(posedge clk) begin
        if (reset) matrix_phase <= MATRIX_IDLE;
        else begin
            case (matrix_phase)
                MATRIX_IDLE: if (matrix_start && matrix_ready) begin
                    saved_matrix_window <= matrix_head_window;
                    saved_matrix_head <= matrix_head_index;
                    saved_matrix_source <= matrix_source;
                    saved_matrix_destination <= matrix_destination;
                    saved_matrix_packed <= matrix_source_packed;
                    saved_matrix_peak <= matrix_source_peak_q16;
                    matrix_phase <= READ_MATRIX_DESC;
                end
                READ_MATRIX_DESC: if (descriptor_done) matrix_phase <= descriptor_error ? MATRIX_FAILED : ISSUE_MATRIX;
                ISSUE_MATRIX: if (descriptor_validated) matrix_phase <= RUN_MATRIX;
                RUN_MATRIX, MATRIX_FAILED: if (matrix_done && matrix_done_ready) matrix_phase <= MATRIX_IDLE;
                default: matrix_phase <= MATRIX_IDLE;
            endcase
        end
    end

    w14_caravel_story_control story (
        .wb_clk_i, .wb_rst_i, .wbs_cyc_i, .wbs_stb_i, .wbs_we_i, .wbs_sel_i, .wbs_adr_i, .wbs_dat_i,
        .wbs_ack_o, .wbs_dat_o, .generation_error, .story_busy, .cancel(),
        .command_valid, .command_ready, .command_operation, .command_pass, .command_token, .command_state_base,
        .command_q5, .command_done_valid, .command_done_ready, .command_done_error,
        .logit_valid, .logit_ready, .logit_token, .logit_q16, .logit_last,
        .rom_req_valid(rom_request[0]), .rom_req_ready(rom_ready[0]), .rom_address(rom_addr[0]),
        .rom_byte_valid(byte_valid[0]), .rom_byte_ready(byte_ready[0]), .rom_byte, .rom_byte_error(rom_error),
        .mem_req_valid(mem_request[1]), .mem_req_ready(mem_ready[1]), .mem_req_address(policy_address),
        .mem_req_write(mem_write[1]), .mem_req_data(write_data[1]), .mem_req_enable(write_enable[1]),
        .mem_resp_valid(response[1]), .mem_resp_ready(response_ready[1]),
        .mem_resp_error(common_mem_error), .mem_resp_data(common_mem_data)
    );

    w14_inference_schedule schedule (
        .clk, .reset, .command_valid, .command_ready, .command_operation, .command_pass, .command_token,
        .command_state_base, .command_q5, .command_done_valid, .command_done_error, .command_done_ready,
        .stage_start_valid(stage_start), .stage_start_ready(stage_ready), .stage_done_valid(stage_done),
        .stage_done_error(stage_error), .stage_done_ready, .block_index, .token_id, .state_base, .q5_state
    );

    w14_embedding_stage #(.EXTERNAL_NORMALIZER(1'b1)) embedding (
        .clk, .reset, .start_valid(stage_start[0]), .start_ready(stage_ready[0]), .token_id,
        .scratch_base(VECTOR_BASE), .residual_base(RESIDUAL_BASE),
        .done_valid(stage_done[0]), .done_error(stage_error[0]), .done_ready(stage_done_ready[0]),
        .embedding_want(embed_want), .embedding_credit(embed_credit), .embedding_address(embed_addr),
        .embedding_start(embed_start), .embedding_valid(embed_valid), .embedding_word(aux_word),
        .rom_req_valid(rom_request[1]), .rom_req_ready(rom_ready[1]), .rom_address(rom_addr[1]),
        .rom_byte_valid(byte_valid[1]), .rom_byte_ready(byte_ready[1]), .rom_byte, .rom_byte_error(rom_error),
        .mem_req_valid(mem_request[2]), .mem_req_ready(mem_ready[2]), .mem_req_address(address[2]),
        .mem_req_write(mem_write[2]), .mem_req_data(write_data[2]), .mem_resp_valid(response[2]),
        .mem_resp_ready(response_ready[2]), .mem_resp_error(common_mem_error), .mem_resp_data(common_mem_data),
        .normalizer_request(norm_requests[0]), .normalizer_response(norm_responses[0])
    );

    w14_head_stage #(.EXTERNAL_NORMALIZER(1'b1)) head (
        .clk, .reset, .start_valid(stage_start[3]), .start_ready(stage_ready[3]),
        .residual_base(RESIDUAL_BASE), .normalized_base(VECTOR_BASE),
        .done_valid(stage_done[3]), .done_error(stage_error[3]), .done_ready(stage_done_ready[3]),
        .select_valid(head_select_valid), .select_bulk(head_select_bulk), .select_ready(select_ready && !select_boot_bulk),
        .head_start_valid(head_start), .head_start_rank,
        .head_start_ready(head_ready), .head_error, .head_operand_index(head_index), .head_activation,
        .head_peak_q16(head_peak), .head_result_valid, .head_result_saturated(head_saturated),
        .head_result_ready, .head_result_q16(head_result), .logit_valid, .logit_ready, .logit_token, .logit_q16, .logit_last,
        .rom_req_valid(rom_request[2]), .rom_req_ready(rom_ready[2]), .rom_address(rom_addr[2]),
        .rom_byte_valid(byte_valid[2]), .rom_byte_ready(byte_ready[2]), .rom_byte, .rom_byte_error(rom_error),
        .mem_req_valid(mem_request[3]), .mem_req_ready(mem_ready[3]), .mem_req_address(address[3]),
        .mem_req_write(mem_write[3]), .mem_req_data(write_data[3]), .mem_resp_valid(response[3]),
        .mem_resp_ready(response_ready[3]), .mem_resp_error(common_mem_error), .mem_resp_data(common_mem_data),
        .normalizer_request(norm_requests[1]), .normalizer_response(norm_responses[1]),
        .pack_request(pack_requests[2]), .pack_status(pack_status[2]), .pack_activation, .pack_peak
    );

    w14_ffn_prepare #(.EXTERNAL_NORMALIZER(1'b1)) ffn_prepare (
        .clk, .reset, .start_valid(start_attention_mix || (stage_start[2] && stage_ready[2])), .start_ready(prepare_ready),
        .block_index, .q5_state, .attention_mix(start_attention_mix), .commit_attention_shift(attention_mix_commit),
        .attention_mix_index, .state_base, .residual_base(RESIDUAL_BASE),
        .mixed_base(start_attention_mix ? attention_mix_destination : VECTOR_BASE),
        .normalized_base(start_attention_mix ? attention_mix_normalized_base : VECTOR_BASE),
        .reuse_normalized(start_attention_mix && attention_mix_reuse_normalized),
        .done_valid(prepare_done), .done_error(prepare_error),
        .done_ready(ffn_phase == PREPARE_FFN || (attention_mixing && attention_mix_done_ready)),
        .rom_req_valid(rom_request[4]), .rom_req_ready(rom_ready[4]), .rom_address(rom_addr[4]),
        .rom_byte_valid(byte_valid[4]), .rom_byte_ready(byte_ready[4]), .rom_byte, .rom_byte_error(rom_error),
        .mem_req_valid(mem_request[6]), .mem_req_ready(mem_ready[6]), .mem_req_address(address[6]),
        .mem_req_write(mem_write[6]), .mem_req_data(write_data[6]), .mem_req_enable(write_enable[6]),
        .mem_resp_valid(response[6]), .mem_resp_ready(response_ready[6]),
        .mem_resp_error(common_mem_error), .mem_resp_data(common_mem_data),
        .normalizer_request(norm_requests[2]), .normalizer_response(norm_responses[2])
    );

    w8_vector_norm_share normalize (
        .clk, .reset, .request(norm_requests), .response(norm_responses)
    );

    w14_attention_matrix_descriptor directory (
        .clk, .reset, .start_valid(matrix_start && matrix_ready), .start_ready(descriptor_ready),
        .block_index(matrix_block), .matrix_index, .done_valid(descriptor_done), .done_error(descriptor_error),
        .done_ready(descriptor_validated || (matrix_phase == MATRIX_FAILED && matrix_done_ready)),
        .shape(descriptor_shape), .huffman(descriptor_huffman), .payload(descriptor_payload), .scales(descriptor_scales),
        .lengths(descriptor_lengths), .offsets(descriptor_offsets), .size(descriptor_size),
        .rom_req_valid(rom_request[5]), .rom_req_ready(rom_ready[5]), .rom_address(rom_addr[5]),
        .rom_byte_valid(byte_valid[5]), .rom_byte_ready(byte_ready[5]), .rom_byte, .rom_byte_error(rom_error)
    );

    w14_matrix_sram_client matrix (
        .clk, .reset, .start_valid(matrix_phase == ISSUE_MATRIX), .start_ready(matrix_client_ready),
        .shape(descriptor_shape), .head_window(saved_matrix_window), .head_index(saved_matrix_head),
        .huffman(descriptor_huffman), .payload(descriptor_payload), .scales(descriptor_scales),
        .lengths(descriptor_lengths), .offsets(descriptor_offsets), .size(descriptor_size),
        .source_base(saved_matrix_source), .destination_base(saved_matrix_destination),
        .source_packed(saved_matrix_packed), .source_peak_q16(saved_matrix_peak),
        .done_valid(matrix_client_done), .done_error(matrix_client_error), .done_ready(matrix_phase == RUN_MATRIX && matrix_done_ready),
        .pack_request(pack_requests[0]), .pack_status(pack_status[0]), .pack_activation, .pack_peak,
        .projection_start, .projection_abort, .projection_huffman, .projection_start_ready,
        .projection_shape, .projection_head_window, .projection_head_index,
        .projection_payload, .projection_scales, .projection_lengths, .projection_offsets,
        .projection_size, .projection_peak, .projection_activation_valid, .projection_activation_ready, .projection_activation,
        .projection_result_valid, .projection_result_saturated, .projection_result_ready, .projection_result_row,
        .projection_result, .projection_done, .projection_error, .projection_done_ready,
        .mem_req_valid(mem_request[4]), .mem_req_ready(mem_ready[4]), .mem_req_address(address[4]),
        .mem_req_write(mem_write[4]), .mem_req_data(write_data[4]), .mem_resp_valid(response[4]),
        .mem_resp_ready(response_ready[4]), .mem_resp_error(common_mem_error)
    );

    w14_ffn_head_datapath #(.PROFILE_10MHZ(PROFILE_10MHZ), .ATTENTION_PROJECTION(1'b1)) backend (
        .clk, .reset, .ffn_valid(ffn_phase == START_FFN), .ffn_ready(backend_ffn_ready), .ffn_block(block_index),
        .mixed_base(VECTOR_BASE), .residual_base(RESIDUAL_BASE),
        .ffn_done_valid(backend_ffn_done), .ffn_error(backend_ffn_error),
        .ffn_done_ready(ffn_phase == RUN_FFN && stage_done_ready[2]),
        .pack_request(pack_requests[1]), .pack_status(pack_status[1]), .pack_activation, .pack_peak,
        .projection_start, .projection_abort, .projection_huffman, .projection_start_ready,
        .projection_shape, .projection_head_window, .projection_head_index,
        .projection_payload, .projection_scales, .projection_lengths, .projection_offsets,
        .projection_size, .projection_peak, .projection_activation_valid, .projection_activation_ready, .projection_activation,
        .projection_result_valid, .projection_result_saturated, .projection_result_ready, .projection_result_row,
        .projection_result, .projection_done, .projection_error, .projection_done_ready,
        .select_valid, .select_bulk, .select_ready, .bulk_owner(),
        .head_start_valid(head_start), .head_start_rank, .head_start_ready(head_ready), .head_busy(), .head_error,
        .head_activation, .head_peak_q16(head_peak), .head_operand_offered(), .head_operand_index(head_index),
        .head_result_ready, .head_result_valid, .head_result_saturated(head_saturated), .head_result_q16(head_result),
        .aux_claim, .aux_idle, .ext_sram_epoch_req(external_epoch_req), .aux_grant(), .sram_epoch_granted(epoch_granted),
        .aux_rom_want(aux_want), .aux_rom_credit(aux_credit), .aux_rom_address(aux_addr),
        .aux_rom_start(aux_start), .aux_rom_valid(aux_valid), .aux_rom_word(aux_word),
        .rom_allow_start(1'b1), .bank_dout, .bank_address, .bank_start, .bank_busy, .bank_eval, .bank_read,
        .mem_req_valid(backend_mem_request), .mem_req_ready(mem_ready[0]), .mem_req_address(address[0]),
        .mem_req_write(mem_write[0]), .mem_req_data(write_data[0]), .mem_resp_valid(response[0]),
        .mem_resp_ready(response_ready[0]), .mem_resp_error(common_mem_error), .mem_resp_data(common_mem_data)
    );

    w14_chip_rom_mux #(.BYTE_CLIENTS(6)) rom (
        .clk, .reset, .request_valid(rom_request), .request_ready(rom_ready), .request_address(rom_addr),
        .byte_valid, .byte_ready, .byte_data(rom_byte), .byte_error(rom_error),
        .embedding_want(embed_want), .embedding_credit(embed_credit), .embedding_address(embed_addr),
        .embedding_start(embed_start), .embedding_valid(embed_valid),
        .aux_claim, .aux_idle, .aux_want, .aux_credit, .aux_address(aux_addr), .aux_start, .aux_valid, .aux_word
    );

    w14_vector_pack_share pack (
        .clk, .reset, .request(pack_requests), .status(pack_status),
        .activation(pack_activation), .peak_q16(pack_peak),
        .mem_req_valid(mem_request[7]), .mem_req_ready(mem_ready[7]), .mem_addr(address[7]),
        .mem_resp_valid(response[7]), .mem_resp_ready(response_ready[7]),
        .mem_resp_error(common_mem_error), .mem_read_data(common_mem_data)
    );

    w14_chip_sram_mux #(.EXTERNAL_CLIENTS(7)) sram (
        .clk, .reset, .backend_valid(backend_mem_request), .external_valid(mem_request), .req_ready(mem_ready),
        .req_address(address), .req_write(mem_write),
        .req_data(write_data), .req_enable(write_enable), .resp_valid(response), .resp_ready(response_ready),
        .resp_error(common_mem_error), .resp_data(common_mem_data), .external_epoch_request(external_epoch_req),
        .sram_epoch_granted(epoch_granted), .mem_req_valid, .mem_req_ready, .mem_req_address, .mem_req_write,
        .mem_req_data, .mem_req_enable, .mem_resp_valid, .mem_resp_ready, .mem_resp_error, .mem_resp_data
    );

`ifndef SYNTHESIS
    assert property (@(posedge clk) disable iff (reset)
        mem_request[1] |-> policy_address < 15'd7168)
        else $fatal(1, "Caravel policy access exceeds the W14 state SRAM");
`endif
endmodule
