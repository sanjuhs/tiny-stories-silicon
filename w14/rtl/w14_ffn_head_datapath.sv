// Shared raw99 FFN/head datapath with the live SRAM activation and residual
// client. Other on-chip stages can use the same physical ROM fabric.
module w14_ffn_head_datapath #(
    parameter bit PROFILE_10MHZ = 0,
    parameter int FFN_SCRATCH_BASE = 5831,
    parameter bit ATTENTION_PROJECTION = 0,
    parameter bit COMPACT_DECODERS = 0
) (
    input  logic clk, reset,
    input  logic ffn_valid,
    output logic ffn_ready,
    input  logic [2:0] ffn_block,
    input  logic [12:0] mixed_base, residual_base,
    output logic ffn_done_valid, ffn_error,
    input  logic ffn_done_ready,
    output logic [61:0] pack_request,
    input  logic [2:0] pack_status,
    input  logic [15:0][7:0] pack_activation,
    input  logic [31:0] pack_peak,

    input  logic projection_start, projection_abort, projection_huffman,
    output logic projection_start_ready,
    input  logic [2:0] projection_shape,
    input  logic projection_head_window,
    input  logic [3:0] projection_head_index,
    input  logic [20:0] projection_payload, projection_scales, projection_lengths, projection_offsets, projection_size,
    input  logic [31:0] projection_peak,
    input  logic projection_activation_valid,
    output logic projection_activation_ready,
    input  logic [15:0][7:0] projection_activation,
    output logic projection_result_valid, projection_result_saturated,
    input  logic projection_result_ready,
    output logic [10:0] projection_result_row,
    output logic signed [31:0] projection_result,
    output logic projection_done, projection_error,
    input  logic projection_done_ready,

    input  logic select_valid, select_bulk,
    output logic select_ready, bulk_owner,
    input  logic head_start_valid, head_start_rank,
    output logic head_start_ready, head_busy, head_error,
    input  logic [15:0][7:0] head_activation,
    input  logic [31:0] head_peak_q16,
    output logic head_operand_offered,
    output logic [3:0] head_operand_index,
    input  logic head_result_ready,
    output logic head_result_valid, head_result_saturated,
    output logic signed [31:0] head_result_q16,

    input  logic aux_claim, aux_idle, ext_sram_epoch_req,
    output logic aux_grant, sram_epoch_granted,
    input  logic [98:0] aux_rom_want, aux_rom_credit,
    input  logic [98:0][11:0] aux_rom_address,
    output logic [98:0] aux_rom_start, aux_rom_valid,
    output logic [98:0][31:0] aux_rom_word,
    input  logic rom_allow_start,
    input  logic [98:0][31:0] bank_dout,
    output logic [98:0][11:0] bank_address,
    output logic [98:0] bank_start, bank_busy, bank_eval, bank_read,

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
    logic ffn_active, ffn_engine_active, rejected, inner_select_ready, inner_projection_ready;
    logic [2:0] saved_block;
    logic key_huffman;
    logic [20:0] key_payload_byte, key_scales_byte, value_payload_byte, value_scales_byte;
    logic [20:0] key_lengths_byte, key_offsets_byte, key_payload_bytes;
    logic client_ready, client_done, client_error, client_req, client_req_write, client_resp_ready, client_pending;
    logic ffn_start, inner_ffn_ready, inner_ffn_done, inner_ffn_error, inner_ffn_saturated, inner_ffn_done_ready;
    logic key_act_valid, key_act_ready;
    logic [31:0] key_peak_q16;
    logic [15:0][7:0] key_activation;
    logic ffn_result_valid, ffn_result_ready, ffn_result_saturated;
    logic [7:0] ffn_result_row;
    logic signed [31:0] ffn_result_q16;
    logic [13:0] engine_mem_addr;
    logic [1:0] request, request_ready, request_write, response, response_ready;
    logic [1:0][12:0] address;
    logic [1:0][31:0] request_data;
    logic shared_mem_error;
    logic [31:0] shared_mem_data;
    wire start_accepted = ffn_valid && ffn_ready;
    wire valid_block = ffn_block < 6;
    wire client_mem_accept = request[1] && request_ready[1];
    wire client_mem_retire = response[1] && response_ready[1];

    assign ffn_ready = !reset && !ffn_active && !rejected && client_ready && inner_ffn_ready;
    assign ffn_done_valid = client_done || rejected;
    assign ffn_error = client_error || rejected;
    assign select_ready = !ffn_engine_active && inner_select_ready;
    assign projection_start_ready = !ffn_engine_active && !rejected && inner_projection_ready;
    assign request[1] = client_req && sram_epoch_granted;
    assign request_write[1] = client_req_write;
    assign address[0] = engine_mem_addr[12:0];
    assign response_ready[1] = client_resp_ready;

    always_ff @(posedge clk) begin
        if (reset) begin
            ffn_active <= 0;
            ffn_engine_active <= 0;
            rejected <= 0;
            saved_block <= 0;
            client_pending <= 0;
        end else begin
            if (start_accepted) begin
                saved_block <= ffn_block;
                rejected <= !valid_block;
                ffn_active <= valid_block;
            end else if (ffn_done_valid && ffn_done_ready) begin
                rejected <= 0;
                ffn_active <= 0;
            end
            // A pending FFN cannot reserve the projection engine before it
            // owns the packed vector. The current owner may still need it.
            if (ffn_start && inner_ffn_ready) ffn_engine_active <= 1;
            else if (ffn_done_valid && ffn_done_ready) ffn_engine_active <= 0;
            if (client_mem_accept) client_pending <= 1;
            else if (client_mem_retire) client_pending <= 0;
        end
    end

    w14_frozen_ffn_map descriptors (
        .block_index(saved_block), .valid(), .key_huffman,
        .key_payload_byte, .key_scales_byte, .value_payload_byte, .value_scales_byte,
        .key_lengths_byte, .key_offsets_byte, .key_payload_bytes
    );

    w14_ffn_sram_client client (
        .clk, .reset, .start_valid(ffn_valid && valid_block && ffn_ready), .start_ready(client_ready),
        .mixed_base, .residual_base, .ffn_start_valid(ffn_start), .ffn_start_ready(inner_ffn_ready),
        .key_peak_q16, .key_act_valid, .key_act_ready, .key_activation,
        .ffn_result_valid, .ffn_result_saturated, .ffn_result_ready, .ffn_result_row, .ffn_result_q16,
        .ffn_done_valid(inner_ffn_done), .ffn_done_error(inner_ffn_error), .ffn_done_saturated(inner_ffn_saturated),
        .ffn_done_ready(inner_ffn_done_ready), .done_valid(client_done), .done_error(client_error), .done_ready(ffn_done_ready),
        .pack_request, .pack_status, .pack_activation, .pack_peak,
        .mem_req_valid(client_req), .mem_req_ready(request_ready[1]), .mem_req_address(address[1]),
        .mem_req_write(client_req_write), .mem_req_data(request_data[1]),
        .mem_resp_valid(response[1]), .mem_resp_ready(client_resp_ready),
        .mem_resp_error(shared_mem_error), .mem_resp_data(shared_mem_data)
    );

    w14_raw99_ffn_combined_replay #(
        .READ_AHEAD(1'b1), .STREAM_QUANTIZER(1'b1), .SHARED_HEAD(1'b1), .PROFILE_10MHZ(PROFILE_10MHZ),
        .FFN_PREFETCH_DEPTH(4), .GROUP_VALUE_EPOCH(1'b1), .ROTATE_STRIPE(1'b1),
        .PAIR_VOCABULARY(!COMPACT_DECODERS), .PAIR_HUFFMAN(!COMPACT_DECODERS),
        .LIVE_HEAD_ACTIVATION(1'b1), .RAW99_FFN_DESCRIPTOR(1'b1), .HUFFMAN_FFN_KEY(1'b1),
        .AUXILIARY_ROM_CLIENT(1'b1), .ATTENTION_PROJECTION(ATTENTION_PROJECTION)
    ) engine (
        .clk, .reset, .start_valid(ffn_start), .start_ready(inner_ffn_ready),
        .scratch_base(14'(FFN_SCRATCH_BASE)), .key_peak_q16,
        .key_payload_byte, .key_scales_byte, .value_payload_byte, .value_scales_byte,
        .key_huffman, .key_lengths_byte, .key_offsets_byte, .key_payload_bytes,
        .key_act_valid, .key_act_ready, .key_activation,
        .result_valid(ffn_result_valid), .result_saturated(ffn_result_saturated), .result_ready(ffn_result_ready),
        .result_row(ffn_result_row), .result_q16(ffn_result_q16),
        .done_valid(inner_ffn_done), .done_error(inner_ffn_error), .done_saturated(inner_ffn_saturated),
        .done_ready(inner_ffn_done_ready), .rom_allow_start, .bank_dout, .bank_address, .bank_start, .bank_busy,
        .projection_start(projection_start && !ffn_engine_active && !rejected), .projection_abort, .projection_huffman,
        .projection_start_ready(inner_projection_ready), .projection_shape, .projection_head_window, .projection_head_index,
        .projection_payload, .projection_scales,
        .projection_lengths, .projection_offsets, .projection_size, .projection_peak,
        .projection_activation_valid, .projection_activation_ready, .projection_activation,
        .projection_result_valid, .projection_result_saturated, .projection_result_ready,
        .projection_result_row, .projection_result, .projection_done, .projection_error, .projection_done_ready,
        .bank_eval, .bank_read, .fetching_scales(), .aux_claim(aux_claim && !ffn_engine_active), .aux_idle,
        .aux_sram_epoch_req(ext_sram_epoch_req || client_req || client_pending), .aux_grant,
        .aux_rom_want, .aux_rom_credit, .aux_rom_address, .aux_rom_start, .aux_rom_valid, .aux_rom_word,
        .mem_req_valid(request[0]), .mem_req_write(request_write[0]), .mem_req_ready(request_ready[0]),
        .mem_addr(engine_mem_addr), .mem_write_data(request_data[0]),
        .mem_resp_valid(response[0]), .mem_resp_error(shared_mem_error), .mem_read_data(shared_mem_data),
        .mem_resp_ready(response_ready[0]), .sram_epoch_requested(), .sram_epoch_granted,
        .key_result_taken(), .cache_done(), .loading(), .active_value(), .value_act_taken(), .raw_taken(),
        .scale_taken(), .value_chunk(), .raw_row(), .raw_dot(),
        .select_valid(select_valid && !ffn_engine_active), .select_bulk, .select_ready(inner_select_ready), .bulk_owner,
        .head_start_valid, .head_start_rank, .head_operand_allow(1'b1), .head_start_ready, .head_busy, .head_error,
        .head_operand_taken(), .head_operand_offered, .head_operand_pair(), .head_operand_row(), .head_operand_index,
        .head_activation, .head_activation_extra('0), .head_peak_q16, .head_result_ready,
        .head_result_valid, .head_result_saturated, .head_result_q16,
        .profile_10mhz(), .profile_live_head(), .profile_raw99_ffn(), .profile_huffman_key()
    );

    w8_sram_arbiter #(.CLIENTS(2), .ADDR_BITS(13)) memory (
        .clk, .reset, .req_valid(request), .req_ready(request_ready), .req_address(address),
        .req_write(request_write), .req_data(request_data), .req_enable('1),
        .resp_valid(response), .resp_ready(response_ready), .resp_error(shared_mem_error), .resp_data(shared_mem_data),
        .mem_req_valid, .mem_req_ready, .mem_req_address, .mem_req_write, .mem_req_data, .mem_req_enable(),
        .mem_resp_valid, .mem_resp_ready, .mem_resp_error, .mem_resp_data
    );
endmodule
