// FFN with one dot engine, ROM fabric, row scaler and SRAM port.
// Commands 0, 1, 2, 3 are key, then the three value chunks. The live key
// packer writes activation words 0..239 and value reuses 240..495 for partials.
module w14_raw99_ffn_combined_replay #(
    parameter bit READ_AHEAD = 0,
    parameter bit STREAM_QUANTIZER = 0,
    parameter bit SHARED_HEAD = 0,
    parameter bit PROFILE_10MHZ = 0,
    parameter int FFN_PREFETCH_DEPTH = 2,
    parameter bit GROUP_VALUE_EPOCH = 0,
    parameter int HEAD_ROW_SLOTS = 4,
    parameter bit PAIR_VOCABULARY = 0,
    parameter bit PAIR_HUFFMAN = 1,
    parameter bit ROTATE_STRIPE = 0,
    parameter bit LIVE_HEAD_ACTIVATION = 0,
    parameter bit RAW99_FFN_DESCRIPTOR = 0,
    parameter bit HUFFMAN_FFN_KEY = 0,
    parameter bit AUXILIARY_ROM_CLIENT = 0,
    parameter bit ATTENTION_PROJECTION = 0
) (
    input  logic clk, reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic [13:0] scratch_base,
    input  logic [31:0] key_peak_q16,
    input  logic [20:0] key_payload_byte, key_scales_byte, value_payload_byte, value_scales_byte,
    input  logic key_huffman,
    input  logic [20:0] key_lengths_byte, key_offsets_byte, key_payload_bytes,
    input  logic key_act_valid,
    output logic key_act_ready,
    input  logic [15:0][7:0] key_activation,
    output logic result_valid, result_saturated,
    input  logic result_ready,
    output logic [7:0] result_row,
    output logic signed [31:0] result_q16,
    output logic done_valid, done_error, done_saturated,
    input  logic done_ready,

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

    input  logic rom_allow_start,
    input  logic [98:0][31:0] bank_dout,
    output logic [98:0][11:0] bank_address,
    output logic [98:0] bank_start, bank_busy, bank_eval, bank_read,
    output logic fetching_scales,

    // Hold the auxiliary claim until its admitted ROM requests drain.
    input  logic aux_claim, aux_idle, aux_sram_epoch_req,
    output logic aux_grant,
    input  logic [98:0] aux_rom_want, aux_rom_credit,
    input  logic [98:0][11:0] aux_rom_address,
    output logic [98:0] aux_rom_start, aux_rom_valid,
    output logic [98:0][31:0] aux_rom_word,

    output logic mem_req_valid, mem_req_write,
    input  logic mem_req_ready,
    output logic [13:0] mem_addr,
    output logic [31:0] mem_write_data,
    input  logic mem_resp_valid, mem_resp_error,
    input  logic [31:0] mem_read_data,
    output logic mem_resp_ready,
    output logic sram_epoch_requested, sram_epoch_granted,

    output logic key_result_taken, cache_done, loading, active_value, value_act_taken, raw_taken,
    output logic scale_taken,
    output logic [1:0] value_chunk,
    output logic [10:0] raw_row,
    output logic signed [23:0] raw_dot,

    // Selection requests take precedence over new commands. The selected
    // owner stays in control until its command and accepted results drain.
    input  logic select_valid, select_bulk,
    output logic select_ready, bulk_owner,
    input  logic head_start_valid, head_start_rank, head_operand_allow,
    output logic head_start_ready, head_busy, head_error, head_operand_taken,
    output logic head_operand_offered, head_operand_pair,
    output logic [11:0] head_operand_row,
    output logic [3:0] head_operand_index,
    input  logic [15:0][7:0] head_activation, head_activation_extra,
    input  logic [31:0] head_peak_q16,
    input  logic head_result_ready,
    output logic head_result_valid, head_result_saturated,
    output logic signed [31:0] head_result_q16,
    output logic profile_10mhz, profile_live_head, profile_raw99_ffn, profile_huffman_key
);
    // The slower fixture uses a 300 ns read and a 100 ns quiet SRAM guard.
    localparam logic [3:0] ROM_ADDRESS = PROFILE_10MHZ ? 4'd2 : 4'd5;
    localparam logic [3:0] ROM_RELEASE = PROFILE_10MHZ ? 4'd0 : 4'd1;
    localparam logic [3:0] ROM_READ = PROFILE_10MHZ ? 4'd1 : 4'd2;
    localparam logic [3:0] SRAM_GUARD = PROFILE_10MHZ ? 4'd1 : 4'd2;
    localparam int MATRIX_BANKS = RAW99_FFN_DESCRIPTOR ? 99 : 32;
    localparam int MATRIX_BANK_OFFSET = RAW99_FFN_DESCRIPTOR ? 0 : 64;

    typedef enum logic [3:0] {
        IDLE, START_CACHE, START_KEY, KEY, WAIT_CACHE, LOAD, START_PARTIAL, START_CHUNK, CHUNK, RECOVER, DONE,
        START_PROJECTION, PROJECT, PROJECTION_DONE
    } phase_t;
    phase_t phase;
    logic [13:0] base, load_base;
    logic [31:0] saved_key_peak;
    logic [20:0] saved_key_payload, saved_key_scales, saved_value_payload, saved_value_scales;
    logic [20:0] saved_key_lengths, saved_key_offsets, saved_key_payload_bytes;
    logic saved_key_huffman;
    logic [2:0] saved_projection_shape;
    logic saved_projection_window;
    logic [3:0] saved_projection_head;
    logic [10:0] retired_projection_rows;
    wire [10:0] saved_projection_rows = saved_projection_shape == 2 ? 11'd32 :
                                        saved_projection_shape == 3 ? 11'd64 : 11'd256;
    wire [10:0] saved_projection_columns = saved_projection_shape == 4 ? 11'd32 :
                                           saved_projection_shape == 5 ? 11'd64 : 11'd256;
    wire [10:0] projection_first_row = saved_projection_window ? {3'd0, saved_projection_head, 4'd0} : '0;
    wire [10:0] projection_row_count = saved_projection_window ? 11'd16 : saved_projection_rows;
    wire [10:0] requested_full_rows = projection_shape == 2 ? 11'd32 : projection_shape == 3 ? 11'd64 : 11'd256;
    wire invalid_projection = projection_shape == 0 || projection_shape > 5 ||
        (projection_head_window && (11'({projection_head_index, 4'd0}) >= requested_full_rows));
    wire [20:0] window_payload_offset = projection_shape == 4 ? (21'(projection_head_index) * 21'd112) :
        projection_shape == 5 ? (21'(projection_head_index) * 21'd208) : (21'(projection_head_index) * 21'd832);
    wire shift_ternary_window = projection_head_window && !projection_huffman;
    wire starting_projection = ATTENTION_PROJECTION && phase == START_PROJECTION;
    wire projecting = ATTENTION_PROJECTION && phase == PROJECT;
    wire projection_owned = starting_projection || projecting;
    wire scaling_matrix = phase == KEY || projecting;
    wire matrix_start = phase == START_KEY || phase == START_CHUNK || starting_projection;
    wire matrix_activation_valid = projecting ? projection_activation_valid :
                                   phase == KEY ? key_act_valid : active_value;
    wire [15:0][7:0] matrix_activation = projecting ? projection_activation :
                                      phase == KEY ? key_activation : chunk_activation;
    logic [6:0] load_index;
    logic load_pending, memory_pending;
    logic epoch_rom_allow_start, engine_reset;
    logic [4:0] beat;
    localparam int ACTIVATION_WORDS = SHARED_HEAD && LIVE_HEAD_ACTIVATION ? 128 : 80;
    logic [31:0] activation_words [ACTIVATION_WORDS];
    logic rank_scratch_write;
    logic [6:0] rank_scratch_store, rank_scratch_read;
    logic [3:0][31:0] chunk_activation;

    logic [MATRIX_BANKS-1:0] want, credit;
    logic [MATRIX_BANKS-1:0][11:0] address;
    logic [98:0] huffman_want, huffman_credit;
    logic [98:0][11:0] huffman_address;
    wire huffman_key_active = HUFFMAN_FFN_KEY && saved_key_huffman &&
                              (phase == START_KEY || phase == KEY || projection_owned);
    wire [98:0] matrix_want = aux_grant ? aux_rom_want :
                             huffman_key_active ? huffman_want : (99'(want) << MATRIX_BANK_OFFSET);
    wire [98:0] matrix_credit = aux_grant ? aux_rom_credit :
                               huffman_key_active ? huffman_credit : (99'(credit) << MATRIX_BANK_OFFSET);
    wire [98:0][11:0] matrix_address = aux_grant ? aux_rom_address :
                                     huffman_key_active ? huffman_address :
                                     (1188'(address) << (12 * MATRIX_BANK_OFFSET));
    logic [98:0] bulk_start, captured;
    logic [98:0][31:0] capture_word;
    logic core_start_ready, core_act_ready, core_done, core_error, core_done_ready;
    logic core_dot_valid, core_dot_ready, core_retire_valid, core_retire_ready;
    logic core_result_valid, core_result_ready, key_saturated;
    logic [31:0] core_peak;
    logic [23:0] raw_scale;
    logic signed [31:0] key_result;
    logic ternary_start_ready, ternary_act_ready, ternary_done, ternary_error, ternary_fetching_scales;
    logic ternary_dot_valid, ternary_retire_ready, ternary_result_valid, ternary_saturated;
    logic signed [23:0] ternary_dot;
    logic [23:0] ternary_scale;
    logic [31:0] ternary_peak;
    logic [10:0] ternary_row;
    logic signed [31:0] ternary_result;
    logic huffman_start_ready, huffman_act_ready, huffman_done, huffman_error, huffman_dot_valid;
    logic signed [23:0] huffman_dot;
    logic [23:0] huffman_scale;
    logic [31:0] huffman_peak;

    logic cache_start_ready, cache_key_ready, cache_done_valid, cache_error, cache_saturated;
    logic cache_mem_valid, cache_mem_write, cache_mem_response_ready;
    logic [13:0] cache_mem_addr;
    logic [31:0] cache_mem_data, value_peak;
    logic mul_valid, mul_ready, product_valid, product_ready;
    logic signed [31:0] mul_left, mul_right;
    logic signed [67:0] product;

    logic partial_start_ready, partial_dot_ready, partial_done, partial_error, partial_saturated;
    logic partial_mem_valid, partial_mem_write, partial_mem_response_ready;
    logic [13:0] partial_mem_addr;
    logic [31:0] partial_mem_data;
    logic partial_scale_valid, partial_scale_ready, partial_scale_result_ready;
    logic signed [23:0] partial_dot;
    logic [23:0] partial_scale;
    logic [31:0] partial_peak;
    logic scaler_input_valid, scaler_input_ready, scaler_result_valid, scaler_result_ready;
    logic scaler_saturated;
    logic signed [31:0] scaler_result_q16;

    function automatic logic invalid_bulk_span(input logic [20:0] first_byte, byte_count);
        return first_byte < 21'd284328 || {1'b0, first_byte} + {1'b0, byte_count} > 22'd1544596;
    endfunction

    wire select_huffman_key = HUFFMAN_FFN_KEY && key_huffman;
    wire invalid_key_payload = select_huffman_key ? key_payload_bytes == 0 ||
        invalid_bulk_span(key_payload_byte, key_payload_bytes) || invalid_bulk_span(key_lengths_byte, 21'd8) ||
        invalid_bulk_span(key_offsets_byte, 21'(960 * 3)) : invalid_bulk_span(key_payload_byte, 21'(960 * 52));
    wire invalid_descriptor = RAW99_FFN_DESCRIPTOR &&
        (invalid_key_payload || invalid_bulk_span(key_scales_byte, 21'(960 * 2)) ||
         invalid_bulk_span(value_payload_byte, 21'(256 * 192)) || invalid_bulk_span(value_scales_byte, 21'(256 * 2)));
    wire invalid_span = {1'b0, scratch_base} + 15'd960 > 15'd7168 || key_peak_q16 > 32'h80000000 || invalid_descriptor;
    wire cache_fault = cache_done_valid && cache_error;
    wire key_fault = phase == KEY && core_done && core_error;
    wire chunk_fault = phase == CHUNK && core_done && core_error;
    wire key_finish = phase == KEY && (!core_error || cache_key_ready || cache_fault);
    wire chunk_finish = phase == CHUNK && core_done && partial_done;
    wire take_chunk_dot = partial_dot_ready || partial_error;
    wire abort_matrix = (phase == KEY && cache_fault) || (active_value && partial_error) ||
                        (projecting && projection_abort);
    wire cache_path = phase == KEY || phase == WAIT_CACHE;
    wire raw_mem_request = !reset &&
        (loading ? !load_pending : active_value ? partial_mem_valid : cache_path && cache_mem_valid);
    wire memory_ready = mem_req_ready && sram_epoch_granted;
    wire load_activation_word = loading && mem_resp_valid && mem_resp_ready && !mem_resp_error;
    wire [4:0] activation_group = SHARED_HEAD && LIVE_HEAD_ACTIVATION && !bulk_owner ? rank_scratch_read[6:2] : beat;

    assign engine_reset = reset || phase == RECOVER;
    assign aux_grant = AUXILIARY_ROM_CLIENT && !reset && phase == IDLE && bulk_owner && aux_claim;
    assign aux_rom_start = aux_grant ? bulk_start : '0;
    assign aux_rom_valid = aux_grant ? captured : '0;
    assign aux_rom_word = AUXILIARY_ROM_CLIENT ? capture_word : '0;
    wire bulk_command_ready = !reset && phase == IDLE && bulk_owner && !aux_grant && (!SHARED_HEAD || !select_valid);
    assign start_ready = bulk_command_ready && !(ATTENTION_PROJECTION && projection_start);
    assign projection_start_ready = ATTENTION_PROJECTION && bulk_command_ready;
    assign projection_activation_ready = !reset && projecting && core_act_ready;
    assign projection_result_valid = !reset && projecting && core_result_valid;
    assign projection_result_saturated = projection_result_valid && key_saturated;
    assign projection_result_row = huffman_key_active ? retired_projection_rows : ternary_row;
    assign projection_result = key_result;
    assign projection_done = ATTENTION_PROJECTION && !reset && phase == PROJECTION_DONE;
    assign projection_error = projection_done && done_error;
    assign done_valid = !reset && phase == DONE;
    assign loading = phase == LOAD;
    assign active_value = phase == CHUNK;
    assign key_act_ready = !reset && phase == KEY && core_act_ready;
    assign key_result_taken = phase == KEY && core_result_valid && cache_key_ready;
    assign cache_done = phase == WAIT_CACHE && cache_done_valid;
    assign value_act_taken = active_value && core_act_ready;
    assign raw_taken = active_value && core_result_valid && partial_dot_ready;
    assign scale_taken = scaler_input_valid && scaler_input_ready;
    assign result_saturated = result_valid && scaler_saturated;
    assign profile_10mhz = PROFILE_10MHZ;
    assign profile_live_head = SHARED_HEAD && LIVE_HEAD_ACTIVATION;
    assign profile_raw99_ffn = RAW99_FFN_DESCRIPTOR;
    assign profile_huffman_key = HUFFMAN_FFN_KEY;

    if (HUFFMAN_FFN_KEY && !RAW99_FFN_DESCRIPTOR)
        initial $fatal(1, "Huffman keys require the raw99 FFN descriptor mode");
    if (ATTENTION_PROJECTION && !HUFFMAN_FFN_KEY)
        initial $fatal(1, "W14 attention requires the shared Huffman and ternary engine");

    assign mem_req_valid = raw_mem_request && sram_epoch_granted;
    assign mem_req_write = active_value ? partial_mem_write : cache_path && cache_mem_write;
    assign mem_addr = loading ? load_base + 14'(load_index) : active_value ? partial_mem_addr : cache_mem_addr;
    assign mem_write_data = active_value ? partial_mem_data : cache_mem_data;
    assign mem_resp_ready = !reset &&
        (loading ? load_pending : active_value ? partial_mem_response_ready : cache_path && cache_mem_response_ready);
    // There are no ROM launches while the matrix offers its buffered group
    // of value dots. Retain the quiet epoch across this bounded group.
    wire value_group_sram = GROUP_VALUE_EPOCH && active_value && core_dot_valid;
    assign sram_epoch_requested = !reset && (phase == WAIT_CACHE || loading || raw_mem_request ||
                                             memory_pending || value_group_sram ||
                                             (AUXILIARY_ROM_CLIENT && aux_sram_epoch_req));

    w8_rom_sram_epoch epoch (
        .clk, .reset, .guard_cycles(SRAM_GUARD), .rom_transactions_pending(|bank_busy),
        .rom_eval_or_read(|(bank_eval | bank_read)), .sram_epoch_req(sram_epoch_requested),
        .rom_allow_start(epoch_rom_allow_start), .sram_epoch_grant(sram_epoch_granted)
    );

    for (genvar word = 0; word < 4; ++word) begin : local_read
        assign chunk_activation[word] = activation_words[{activation_group, 2'(word)}];
    end

    // The FFN finishes using this scratch before handing ROM to the head.
    // The rank packer finishes reading it before the next FFN can use it.
    always_ff @(posedge clk) begin
        if (load_activation_word || rank_scratch_write)
            activation_words[rank_scratch_write ? rank_scratch_store : load_index] <=
                rank_scratch_write ? head_result_q16 : mem_read_data;
    end

    // Key dots use the row scaler directly. Chunk dots retire on their raw
    // handshake; the partial engine returns its final sums to that scaler.
    assign core_dot_ready = scaling_matrix ? scaler_input_ready : active_value && take_chunk_dot;
    assign core_retire_valid = scaling_matrix ? scaler_result_valid : active_value && core_dot_valid;
    assign core_result_ready = projecting ? projection_result_ready :
                               phase == KEY ? (cache_key_ready || cache_fault) : active_value && take_chunk_dot;
    assign core_done_ready = key_finish || chunk_finish || projecting;
    assign scaler_input_valid = scaling_matrix ? core_dot_valid : active_value && partial_scale_valid;
    assign scaler_result_ready = scaling_matrix ? core_retire_ready : active_value && partial_scale_result_ready;
    assign partial_scale_ready = active_value && scaler_input_ready;
    assign core_start_ready = huffman_key_active ? huffman_start_ready : ternary_start_ready;
    assign core_act_ready = huffman_key_active ? huffman_act_ready : ternary_act_ready;
    assign core_done = huffman_key_active ? huffman_done : ternary_done;
    assign core_error = huffman_key_active ? huffman_error : ternary_error;
    assign core_dot_valid = huffman_key_active ? huffman_dot_valid : ternary_dot_valid;
    assign core_retire_ready = huffman_key_active ? core_result_ready : ternary_retire_ready;
    assign core_result_valid = huffman_key_active ? scaler_result_valid : ternary_result_valid;
    assign key_saturated = huffman_key_active ? scaler_saturated : ternary_saturated;
    assign key_result = huffman_key_active ? scaler_result_q16 : ternary_result;
    assign raw_dot = huffman_key_active ? huffman_dot : ternary_dot;
    assign raw_scale = huffman_key_active ? huffman_scale : ternary_scale;
    assign core_peak = huffman_key_active ? huffman_peak : ternary_peak;
    assign raw_row = ternary_row;
    assign fetching_scales = !huffman_key_active && ternary_fetching_scales;

    w14_x32_recurrent_ternary #(
        .BANK_BITS(5), .ROWS(960), .COLUMNS(256), .PAYLOAD_BYTE(197885), .SCALES_BYTE(247805),
        .SECOND_MATRIX(1'b1), .SECOND_ROWS(256), .SECOND_COLUMNS(320),
        .SECOND_PAYLOAD_BYTE(249725), .SECOND_SCALES_BYTE(298877), .SECOND_PAYLOAD_CHUNKS(3),
        .READ_AHEAD(READ_AHEAD), .PREFETCH_DEPTH(FFN_PREFETCH_DEPTH), .ROTATE_STRIPE(ROTATE_STRIPE),
        .RAW99_DESCRIPTOR(RAW99_FFN_DESCRIPTOR), .RAW99_GROUPED(RAW99_FFN_DESCRIPTOR),
        .W14_ATTENTION(ATTENTION_PROJECTION)
    ) matrix (
        .clk, .reset(engine_reset), .owns_rom(bulk_owner && !huffman_key_active),
        .abort(abort_matrix && !huffman_key_active),
        .start_valid(matrix_start && !huffman_key_active),
        .start_ready(ternary_start_ready), .matrix_index(phase == START_CHUNK ? value_chunk + 2'd1 : 2'd0),
        .attention_shape(projection_owned ? saved_projection_shape : 3'd0),
        .attention_window(projection_owned && saved_projection_window),
        .descriptor_payload_byte(phase == START_CHUNK ? saved_value_payload : saved_key_payload),
        .descriptor_scales_byte(phase == START_CHUNK ? saved_value_scales : saved_key_scales),
        .peak_q16(saved_key_peak), .act_valid(!huffman_key_active && matrix_activation_valid),
        .act_ready(ternary_act_ready),
        .activation(matrix_activation),
        .rom_want(want), .rom_credit(credit), .rom_address(address),
        .rom_start(huffman_key_active || aux_grant ? '0 : bulk_start[MATRIX_BANK_OFFSET +: MATRIX_BANKS]),
        .rom_valid(huffman_key_active || aux_grant ? '0 : captured[MATRIX_BANK_OFFSET +: MATRIX_BANKS]),
        .rom_word(capture_word[MATRIX_BANK_OFFSET +: MATRIX_BANKS]),
        .scale_valid(ternary_dot_valid), .scale_ready(core_dot_ready && !huffman_key_active),
        .scale_dot(ternary_dot), .scale_peak(ternary_peak), .scale_q24(ternary_scale),
        .scaled_valid(core_retire_valid && !huffman_key_active), .scaled_ready(ternary_retire_ready),
        .scaled_saturated(scaling_matrix && scaler_saturated), .scaled_q16(scaler_result_q16),
        .result_valid(ternary_result_valid), .result_saturated(ternary_saturated), .result_q16(ternary_result),
        .result_row(ternary_row), .result_ready(core_result_ready && !huffman_key_active),
        .done_valid(ternary_done), .done_error(ternary_error), .done_ready(core_done_ready && !huffman_key_active),
        .idle(), .fetching_scales(ternary_fetching_scales)
    );

    if (HUFFMAN_FFN_KEY) begin : huffman_ffn
        logic [15:0][7:0] saved_activation;
        logic [10:0] accepted_beats;
        logic [3:0] symbol_index;
        logic beat_valid, symbol_ready, projection_done, projection_error;
        logic [5:0] scaler_pending;
        wire take_symbols = beat_valid && symbol_ready;
        wire last_symbols = take_symbols && symbol_index == (PAIR_HUFFMAN ? 4'd14 : 4'd15);
        wire take_beat = matrix_activation_valid && huffman_act_ready;
        wire [10:0] beat_limit = !projecting ? 11'd1920 : saved_projection_shape == 1 ? 11'd512 :
                    (saved_projection_shape == 3 || saved_projection_shape == 5) ? 11'd128 : 11'd64;
        wire [10:0] window_beat_limit = saved_projection_shape == 4 ? 11'd4 :
                                        saved_projection_shape == 5 ? 11'd8 : 11'd32;
        wire scale_issued = huffman_key_active && huffman_dot_valid && core_dot_ready;
        wire scale_retired = huffman_key_active && scaler_result_valid && core_result_ready;

        assign huffman_act_ready = !reset && scaling_matrix && huffman_key_active && !abort_matrix &&
                                   accepted_beats < (projecting && saved_projection_window ? window_beat_limit : beat_limit) &&
                                   (!beat_valid || last_symbols);
        assign huffman_done = projection_done && scaler_pending == 0;
        assign huffman_error = projection_error;

        w14_raw99_huffman_projection #(.ROTATE_STRIPE(ROTATE_STRIPE), .PAIR_WEIGHTS(PAIR_HUFFMAN)) key_projection (
            .clk, .reset(engine_reset), .abort(huffman_key_active && abort_matrix),
            .start_valid(huffman_key_active && matrix_start), .start_ready(huffman_start_ready),
            .rows(projection_owned ? saved_projection_rows : 11'd960),
            .columns(projection_owned ? saved_projection_columns : 11'd256),
            .first_row(projection_owned ? projection_first_row : 11'd0),
            .scan_rows(projection_owned ? projection_row_count : 11'd960),
            .lengths_byte(saved_key_lengths), .offsets_byte(saved_key_offsets),
            .scales_byte(saved_key_scales), .payload_byte(saved_key_payload), .payload_bytes(saved_key_payload_bytes),
            .peak_q16(saved_key_peak), .activation_valid(beat_valid), .activation_ready(symbol_ready),
            .activation_wanted(), .activation_index(), .activation(saved_activation[symbol_index]),
            .next_activation(PAIR_HUFFMAN ? saved_activation[symbol_index | 4'd1] : 8'sd0), .dot_valid(huffman_dot_valid),
            .dot_ready(huffman_key_active && core_dot_ready), .dot_row(),
            .dot(huffman_dot), .dot_scale_q24(huffman_scale), .dot_peak_q16(huffman_peak),
            .done_valid(projection_done), .done_error(projection_error),
            .done_ready(huffman_key_active && huffman_done && core_done_ready),
            .rom_want(huffman_want), .rom_credit(huffman_credit), .rom_address(huffman_address),
            .rom_start(huffman_key_active ? bulk_start : '0),
            .rom_valid(huffman_key_active ? captured : '0), .rom_word(capture_word)
        );

        always_ff @(posedge clk) begin
            if (engine_reset || (huffman_key_active && matrix_start && huffman_start_ready)) begin
                accepted_beats <= 0;
                beat_valid <= 0;
                symbol_index <= 0;
                scaler_pending <= 0;
            end else begin
                if (take_symbols) symbol_index <= symbol_index + (PAIR_HUFFMAN ? 4'd2 : 4'd1);
                if (take_beat) begin
                    saved_activation <= matrix_activation;
                    accepted_beats <= accepted_beats + 1'b1;
                    beat_valid <= 1;
                end else if (last_symbols) beat_valid <= 0;
                case ({scale_issued, scale_retired})
                    2'b10: scaler_pending <= scaler_pending + 1'b1;
                    2'b01: scaler_pending <= scaler_pending - 1'b1;
                    default: begin end
                endcase
            end
        end
    end else begin : ternary_ffn_only
        assign huffman_want = '0;
        assign huffman_credit = '0;
        assign huffman_address = '0;
        assign huffman_start_ready = 1'b0;
        assign huffman_act_ready = 1'b0;
        assign huffman_done = 1'b0;
        assign huffman_error = 1'b0;
        assign huffman_dot_valid = 1'b0;
        assign huffman_dot = '0;
        assign huffman_scale = '0;
        assign huffman_peak = '0;
    end

    if (SHARED_HEAD) begin : shared_head
        logic fabric_select_ready, fabric_head_start_ready, fabric_head_error;
        logic invalid_head_command, head_scaler_saturated;
        logic operand_valid, operand_ready, operand_last, accumulator_ready;
        logic [15:0][7:0] weight;
        logic [15:0][3:0] weight_extra;
        logic [23:0] row_scale;
        logic [12:0] head_rows_in_flight;
        logic [31:0] accepted_head_peak;
        logic [31:0] packed_peak;
        logic packed_ready, active_rank;
        logic [127:0] packed_activation, packed_next;
        wire head_results_drained = head_rows_in_flight == 0;
        wire select_allowed = bulk_owner || head_results_drained;
        wire use_packed_peak = LIVE_HEAD_ACTIVATION && !head_start_rank;
        wire rank_errored = active_rank && fabric_head_error;
        wire head_command_allowed = !select_valid && head_results_drained &&
                                    (!use_packed_peak || (packed_ready && !rank_errored));
        wire invalid_head_peak = !use_packed_peak && head_peak_q16 > 32'h80000000;
        wire accept_rank = head_start_valid && head_start_ready && head_start_rank;
        wire packed_operand = LIVE_HEAD_ACTIVATION && !active_rank;
        wire head_row_issued = head_operand_taken && operand_last;
        wire head_row_retired = head_result_valid && head_result_ready;

        assign select_ready = select_allowed && fabric_select_ready;
        assign head_start_ready = head_command_allowed && fabric_head_start_ready;
        assign head_error = invalid_head_command || fabric_head_error;
        assign head_result_saturated = head_result_valid && head_scaler_saturated;
        assign operand_ready = head_operand_allow && accumulator_ready;
        assign head_operand_offered = operand_valid;
        assign head_operand_taken = operand_valid && operand_ready;

        if (LIVE_HEAD_ACTIVATION) begin : live_activation
            w14_rank_activation_pack pack (
                .clk, .reset(engine_reset),
                .restart(accept_rank || rank_errored || (select_valid && select_ready && select_bulk)),
                .rank_valid(active_rank && head_row_retired),
                .rank_q16(head_result_q16), .store_valid(rank_scratch_write),
                .store_index(rank_scratch_store), .read_index(rank_scratch_read),
                .read_q16(chunk_activation[rank_scratch_read[1:0]]), .beat(head_operand_index[2:0]),
                .ready(packed_ready), .peak_q16(packed_peak),
                .activation(packed_activation), .activation_next(packed_next)
            );
        end else begin : external_activation
            assign rank_scratch_write = 1'b0;
            assign rank_scratch_store = '0;
            assign rank_scratch_read = '0;
            assign packed_ready = 1'b0;
            assign packed_peak = '0;
            assign packed_activation = '0;
            assign packed_next = '0;
        end

        w14_x32_shared_rom #(.BANKS(99), .ROW_SLOTS(HEAD_ROW_SLOTS), .PAIR_VOCABULARY(PAIR_VOCABULARY)) fabric (
            .clk, .reset, .rom_allow_start(rom_allow_start && epoch_rom_allow_start),
            .address_cycles(ROM_ADDRESS), .release_cycles(ROM_RELEASE), .read_cycles(ROM_READ),
            .select_valid(select_valid && select_allowed), .select_bulk, .select_ready(fabric_select_ready), .bulk_owner,
            .head_start_valid(head_start_valid && head_command_allowed && !invalid_head_peak), .head_start_rank,
            .head_start_ready(fabric_head_start_ready), .head_busy, .head_error(fabric_head_error),
            .operand_valid, .operand_ready, .operand_last, .operand_row(head_operand_row),
            .operand_index(head_operand_index), .weight, .operand_pair(head_operand_pair), .weight_extra,
            .row_scale_q24(row_scale),
            .bulk_idle(phase == IDLE && (!aux_grant || aux_idle)), .bulk_want(matrix_want),
            .bulk_address(matrix_address), .bulk_response_ready(matrix_credit),
            .bulk_start, .bulk_response_valid(captured), .bulk_response_word(capture_word),
            .bank_dout, .bank_address, .bank_start, .bank_busy, .bank_eval, .bank_read
        );

        w14_int8_shared_projection #(.PAIR_VOCABULARY(PAIR_VOCABULARY)) projection (
            .clk, .reset(engine_reset), .operand_valid(operand_valid && head_operand_allow),
            .operand_ready(accumulator_ready), .operand_last,
            .activation(packed_operand ? packed_activation : head_activation), .weight,
            .operand_pair(head_operand_pair),
            .activation_extra(packed_operand ? packed_next : head_activation_extra), .weight_extra,
            .peak_q16(accepted_head_peak), .row_scale_q24(row_scale), .head_result_valid, .head_result_ready,
            .head_result_q16, .head_saturated(head_scaler_saturated), .recurrent_valid(scaler_input_valid),
            .recurrent_ready(scaler_input_ready), .recurrent_dot(scaling_matrix ? raw_dot : partial_dot),
            .recurrent_peak_q16(scaling_matrix ? core_peak : partial_peak),
            .recurrent_scale_q24(scaling_matrix ? raw_scale : partial_scale),
            .recurrent_result_valid(scaler_result_valid), .recurrent_result_ready(scaler_result_ready),
            .recurrent_result_q16(scaler_result_q16), .recurrent_saturated(scaler_saturated)
        );

        // The feeder can become idle while its final scaled row is held.
        always_ff @(posedge clk) begin
            if (reset) begin
                head_rows_in_flight <= 0;
                invalid_head_command <= 0;
                accepted_head_peak <= 0;
                active_rank <= 0;
            end
            else begin
                if (head_start_valid && head_start_ready) begin
                    invalid_head_command <= invalid_head_peak;
                    if (!invalid_head_peak) begin
                        active_rank <= head_start_rank;
                        accepted_head_peak <= use_packed_peak ? packed_peak : head_peak_q16;
                    end
                end
                case ({head_row_issued, head_row_retired})
                    2'b10: head_rows_in_flight <= head_rows_in_flight + 1'b1;
                    2'b01: head_rows_in_flight <= head_rows_in_flight - 1'b1;
                    default: begin end
                endcase
            end
        end

`ifndef SYNTHESIS
        always_ff @(posedge clk)
            if (!reset && head_row_retired)
                assert (head_rows_in_flight != 0) else $fatal(1, "Unissued head row retired");
`endif
    end else begin : standalone
        assign rank_scratch_write = 1'b0;
        assign rank_scratch_store = '0;
        assign rank_scratch_read = '0;
        assign bulk_owner = 1'b1;
        assign select_ready = 1'b0;
        assign head_start_ready = 1'b0;
        assign head_busy = 1'b0;
        assign head_error = 1'b0;
        assign head_operand_offered = 1'b0;
        assign head_operand_pair = 1'b0;
        assign head_operand_taken = 1'b0;
        assign head_operand_row = '0;
        assign head_operand_index = '0;
        assign head_result_valid = 1'b0;
        assign head_result_saturated = 1'b0;
        assign head_result_q16 = '0;
        assign bulk_start = bank_start;

        // The standalone instance also clears its arbiter cursor on local
        // recovery. The shared fabric retains its cursor and owner.
        w14_x32_rom102_fabric #(.BANKS(99)) fabric (
            .clk, .reset(engine_reset), .allow_start(rom_allow_start && epoch_rom_allow_start),
            .address_cycles(ROM_ADDRESS), .release_cycles(ROM_RELEASE), .read_cycles(ROM_READ),
            .want(matrix_want & matrix_credit), .request_address(matrix_address),
            .response_valid(captured), .response_word(capture_word),
            .bank_dout, .bank_address, .bank_start, .bank_busy, .bank_eval, .bank_read
        );

        w14_row_scale_stream scaler (
            .clk, .reset(engine_reset), .dot_valid(scaler_input_valid), .dot_ready(scaler_input_ready), .dot_client(1'b1),
            .dot(scaling_matrix ? raw_dot : partial_dot), .peak_q16(scaling_matrix ? core_peak : partial_peak),
            .row_scale_q24(scaling_matrix ? raw_scale : partial_scale),
            .result_valid(scaler_result_valid), .result_ready(scaler_result_ready), .result_client(),
            .result_q16(scaler_result_q16), .saturated(scaler_saturated)
        );
    end

    w14_ffn_key_cache #(.CHANNELS(960), .STREAM_PACK(1'b1), .STREAM_QUANTIZER(STREAM_QUANTIZER)) cache (
        .clk, .reset(engine_reset), .start_valid(phase == START_CACHE), .start_ready(cache_start_ready), .scratch_base(base),
        .key_valid(phase == KEY && (core_result_valid || key_fault)), .key_ready(cache_key_ready),
        .key_q16(key_result), .key_error(key_fault), .done_valid(cache_done_valid), .done_ready(phase == WAIT_CACHE),
        .done_error(cache_error), .done_saturated(cache_saturated), .peak_q16(value_peak),
        .mem_req_valid(cache_mem_valid), .mem_req_write(cache_mem_write), .mem_req_ready(cache_path && memory_ready),
        .mem_addr(cache_mem_addr), .mem_write_data(cache_mem_data), .mem_resp_valid(cache_path && mem_resp_valid),
        .mem_resp_error, .mem_read_data, .mem_resp_ready(cache_mem_response_ready),
        .mul_valid, .mul_ready, .mul_left, .mul_right, .product_valid, .product_ready, .product
    );

    wkv_mac_pipelined #(.EXPOSE_RAW_SUM(1'b1)) cache_multiply (
        .clk, .reset(engine_reset), .operand_valid(mul_valid), .operand_ready(mul_ready), .operand_last(1'b1),
        .left(mul_left), .right(mul_right), .result_valid(product_valid), .result(), .raw_result(product)
    );

    w14_ffn_value_partial partial (
        .clk, .reset(engine_reset), .start_valid(phase == START_PARTIAL), .start_ready(partial_start_ready),
        .chunk(value_chunk), .partial_base(base + 14'd240), .peak_q16(value_peak),
        .dot_valid(active_value && (core_result_valid || chunk_fault)), .dot_error(chunk_fault),
        .dot_ready(partial_dot_ready), .dot_row(raw_row), .dot(raw_dot), .dot_scale_q24(raw_scale),
        .mem_req_valid(partial_mem_valid), .mem_req_write(partial_mem_write), .mem_req_ready(active_value && memory_ready),
        .mem_addr(partial_mem_addr), .mem_write_data(partial_mem_data), .mem_resp_valid(active_value && mem_resp_valid),
        .mem_resp_error, .mem_read_data, .mem_resp_ready(partial_mem_response_ready),
        .scale_valid(partial_scale_valid), .scale_ready(partial_scale_ready), .scale_dot(partial_dot),
        .scale_peak_q16(partial_peak), .scale_weight_q24(partial_scale),
        .scale_result_valid(active_value && scaler_result_valid), .scale_result_ready(partial_scale_result_ready),
        .scale_result_saturated(scaler_saturated), .scale_result_q16(scaler_result_q16),
        .result_valid, .result_ready, .result_row, .result_q16,
        .done_valid(partial_done), .done_ready(chunk_finish), .done_error(partial_error), .done_saturated(partial_saturated)
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            value_chunk <= 0;
            load_index <= 0;
            load_pending <= 0;
            memory_pending <= 0;
            beat <= 0;
            done_error <= 0;
            done_saturated <= 0;
            retired_projection_rows <= 0;
            saved_projection_shape <= 0;
            saved_projection_window <= 0;
            saved_projection_head <= 0;
        end else begin
            if (mem_req_valid && mem_req_ready) memory_pending <= 1;
            else if (mem_resp_valid && mem_resp_ready) memory_pending <= 0;
            if (key_result_taken && key_saturated) done_saturated <= 1;
            if (projection_result_valid && projection_result_ready)
                retired_projection_rows <= retired_projection_rows + 1'b1;
            case (phase)
                IDLE: if (projection_start && projection_start_ready) begin
                    saved_key_peak <= projection_peak;
                    saved_key_payload <= projection_payload + (shift_ternary_window ? window_payload_offset : 21'd0);
                    saved_key_scales <= projection_scales + (shift_ternary_window ? {12'd0, projection_head_index, 5'd0} : 21'd0);
                    saved_key_huffman <= projection_huffman;
                    saved_key_lengths <= projection_lengths;
                    saved_key_offsets <= projection_offsets;
                    saved_key_payload_bytes <= projection_size;
                    saved_projection_shape <= projection_shape;
                    saved_projection_window <= projection_head_window;
                    saved_projection_head <= projection_head_index;
                    retired_projection_rows <= 0;
                    done_error <= invalid_projection;
                    phase <= invalid_projection ? PROJECTION_DONE : START_PROJECTION;
                end else if (start_valid && start_ready) begin
                    base <= scratch_base;
                    load_base <= scratch_base;
                    saved_key_peak <= key_peak_q16;
                    saved_key_payload <= key_payload_byte;
                    saved_key_scales <= key_scales_byte;
                    saved_value_payload <= value_payload_byte;
                    saved_value_scales <= value_scales_byte;
                    saved_key_huffman <= select_huffman_key;
                    saved_key_lengths <= key_lengths_byte;
                    saved_key_offsets <= key_offsets_byte;
                    saved_key_payload_bytes <= key_payload_bytes;
                    value_chunk <= 0;
                    load_index <= 0;
                    load_pending <= 0;
                    done_error <= invalid_span;
                    done_saturated <= 0;
                    phase <= invalid_span ? DONE : START_CACHE;
                end
                START_CACHE: if (cache_start_ready) phase <= START_KEY;
                START_KEY: if (core_start_ready) phase <= KEY;
                KEY: if (core_done && key_finish) begin
                    done_error <= core_error;
                    phase <= WAIT_CACHE;
                end
                WAIT_CACHE: if (cache_done_valid) begin
                    done_error <= done_error || cache_error;
                    done_saturated <= done_saturated || cache_saturated;
                    phase <= done_error || cache_error ? RECOVER : LOAD;
                end
                LOAD: begin
                    if (mem_req_valid && mem_req_ready) load_pending <= 1;
                    if (mem_resp_valid && mem_resp_ready) begin
                        load_pending <= 0;
                        if (mem_resp_error) begin
                            done_error <= 1;
                            phase <= RECOVER;
                        end else begin
                            if (load_index == 7'd79) phase <= START_PARTIAL;
                            else load_index <= load_index + 1'b1;
                        end
                    end
                end
                START_PARTIAL: if (partial_start_ready) phase <= START_CHUNK;
                START_CHUNK: if (core_start_ready) begin
                    beat <= 0;
                    phase <= CHUNK;
                end
                CHUNK: begin
                    if (value_act_taken) beat <= beat == 5'd19 ? '0 : beat + 1'b1;
                    if (chunk_finish) begin
                        done_error <= core_error || partial_error;
                        done_saturated <= done_saturated || partial_saturated;
                        if (core_error || partial_error) phase <= RECOVER;
                        else if (value_chunk == 2) phase <= DONE;
                        else begin
                            value_chunk <= value_chunk + 1'b1;
                            load_base <= load_base + 14'd80;
                            load_index <= 0;
                            phase <= LOAD;
                        end
                    end
                end
                RECOVER: phase <= DONE;
                DONE: if (done_ready) phase <= IDLE;
                START_PROJECTION: if (core_start_ready) phase <= PROJECT;
                PROJECT: if (core_done) begin
                    done_error <= core_error || projection_abort || retired_projection_rows != projection_row_count;
                    phase <= PROJECTION_DONE;
                end
                PROJECTION_DONE: if (projection_done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end

`ifndef SYNTHESIS
    assert property (@(posedge clk) disable iff (reset)
        mem_req_valid && !mem_req_ready |=>
        mem_req_valid && $stable({mem_req_write, mem_addr, mem_write_data}))
        else $fatal(1, "FFN changed an offered SRAM request");

    always_ff @(posedge clk) begin
        if (!reset) begin
            assert (!rank_scratch_write || (!bulk_owner && !load_activation_word))
                else $fatal(1, "rank wrote FFN-owned activation scratch");
            assert (!product_valid || product_ready) else $fatal(1, "FFN square product lost");
            if (phase == RECOVER)
                assert (!memory_pending && bank_busy == 0 && !scaler_result_valid)
                    else $fatal(1, "FFN recovery entered with accepted work in flight");
        end
    end
`endif
endmodule
