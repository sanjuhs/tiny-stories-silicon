// Read a fixed-stripe matrix or an admitted raw99 virtual descriptor. A
// three-chunk value descriptor can share the tile with its key matrix.
module w14_x32_recurrent_ternary #(
    parameter int BANK_BITS = 5,
    parameter int ROWS = 896,
    parameter int COLUMNS = 256,
    parameter int PAYLOAD_BYTE = 160509,
    parameter int SCALES_BYTE = 207101,
    parameter bit REGISTERED_WORD_READY = 0,
    parameter bit SECOND_MATRIX = 0,
    parameter int SECOND_ROWS = ROWS,
    parameter int SECOND_COLUMNS = COLUMNS,
    parameter int SECOND_PAYLOAD_BYTE = PAYLOAD_BYTE,
    parameter int SECOND_SCALES_BYTE = SCALES_BYTE,
    parameter int SECOND_PAYLOAD_CHUNKS = 1,
    parameter int PAYLOAD_CHUNKS = 1,
    parameter bit READ_AHEAD = 0,
    parameter int PREFETCH_DEPTH = 2,
    parameter bit ROTATE_STRIPE = 0,
    parameter bit RAW99_DESCRIPTOR = 0,
    parameter bit RAW99_GROUPED = 0,
    parameter bit W14_ATTENTION = 0,
    localparam int BANKS = RAW99_DESCRIPTOR ? 99 : 1 << ((BANK_BITS >= 1 && BANK_BITS <= 6) ? BANK_BITS : 1)
) (
    input  logic clk, reset, owns_rom,
    // Hold abort until the error completion. Already-issued reads and
    // scaler results drain, and an offered scaler input retains its beat.
    input  logic abort,
    input  logic start_valid,
    output logic start_ready,
    input  logic [1:0] matrix_index,
    input  logic [2:0] attention_shape,
    input  logic attention_window,
    input  logic [20:0] descriptor_payload_byte, descriptor_scales_byte,
    input  logic [31:0] peak_q16,
    input  logic act_valid,
    output logic act_ready,
    input  logic [15:0][7:0] activation,
    output logic [BANKS-1:0] rom_want, rom_credit,
    output logic [BANKS-1:0][11:0] rom_address,
    input  logic [BANKS-1:0] rom_start, rom_valid,
    input  logic [BANKS-1:0][31:0] rom_word,
    output logic scale_valid,
    input  logic scale_ready,
    output logic signed [23:0] scale_dot,
    output logic [31:0] scale_peak,
    output logic [23:0] scale_q24,
    input  logic scaled_valid, scaled_saturated,
    input  logic signed [31:0] scaled_q16,
    output logic scaled_ready,
    output logic result_valid, result_saturated,
    output logic signed [31:0] result_q16,
    output logic [10:0] result_row,
    input  logic result_ready,
    output logic done_valid, done_error,
    input  logic done_ready,
    output logic idle, fetching_scales
);
    localparam int ROW_BYTES = (COLUMNS + 4) / 5;
    localparam int SECOND_ROW_BYTES = (SECOND_COLUMNS + 4) / 5;
    localparam int ROW_STRIDE = ROW_BYTES * PAYLOAD_CHUNKS;
    localparam bit CHUNK_MODE = PAYLOAD_CHUNKS == 3;
    localparam int SECOND_ROW_STRIDE = SECOND_ROW_BYTES * SECOND_PAYLOAD_CHUNKS;
    localparam bit KEY_VALUE_MODE = SECOND_MATRIX && SECOND_PAYLOAD_CHUNKS == 3;
    localparam int SCALE_SKIP = SCALES_BYTE % 4;
    localparam int SCALE_WORDS = (SCALE_SKIP + 19) / 4;
    localparam int WORD_BITS = RAW99_DESCRIPTOR ? 19 : BANK_BITS + 12;
    localparam int BYTE_BITS = WORD_BITS + 2;
    localparam int GROUP_BITS = BANK_BITS < 3 ? BANK_BITS : 3;
    localparam int BANKS_PER_GROUP = 1 << GROUP_BITS;
    localparam int GROUPS = BANKS / BANKS_PER_GROUP;
    localparam logic [7:0] SCALE_MASK = 8'((1 << SCALE_WORDS) - 1);
    typedef logic [WORD_BITS-1:0] word_index_t;
    typedef logic [BYTE_BITS-1:0] byte_index_t;
    typedef enum logic [2:0] {IDLE, SCALES, TILE_START, WEIGHTS, EMIT, DRAIN, DONE} phase_t;
    phase_t phase;

    byte_index_t payload_group, scales_group;
    byte_index_t row_start [8];
    logic [7:0][1:0] first_skip;
    logic [7:0] pending, captured, raw_ready;
    logic [7:0][31:0] packets;
    logic [BANKS-1:0] bank_reserved;
    logic [7:0][15:0] scale_halves;
    logic [7:0][23:0] row_scales;
    logic [7:0] bad_scale;
    logic [7:0][31:0] dots;
    logic tile_start_ready, tile_valid, tile_error, tile_take, tile_act_ready;
    logic [2:0] emit_lane;
    logic [10:0] issued_rows, retired_rows;
    logic active_second_matrix, active_scales;
    logic [2:0] active_attention_shape;
    logic active_attention_window;
    // The frozen blocks only use these five attention matrix shapes.
    // {rows, columns, bytes per row} keeps the address increments constant.
    function automatic logic [30:0] attention_dimensions(input logic [2:0] shape);
        case (shape)
            3'd1: return {11'd256, 11'd256, 9'd52};
            3'd2: return {11'd32, 11'd256, 9'd52};
            3'd3: return {11'd64, 11'd256, 9'd52};
            3'd4: return {11'd256, 11'd32, 9'd7};
            3'd5: return {11'd256, 11'd64, 9'd13};
            default: return '0;
        endcase
    endfunction
    function automatic logic [BYTE_BITS:0] attention_span(input logic [2:0] shape);
        case (shape)
            3'd1: return (BYTE_BITS+1)'(256 * 52);
            3'd2: return (BYTE_BITS+1)'(32 * 52);
            3'd3: return (BYTE_BITS+1)'(64 * 52);
            3'd4: return (BYTE_BITS+1)'(256 * 7);
            3'd5: return (BYTE_BITS+1)'(256 * 13);
            default: return '0;
        endcase
    endfunction
    logic no_more_words;
    wire accept_command = start_valid && start_ready;
    wire command_attention = W14_ATTENTION && attention_shape != 0;
    wire use_attention = W14_ATTENTION && active_attention_shape != 0;
    wire [30:0] command_dimensions = attention_dimensions(attention_shape);
    wire [30:0] active_dimensions = attention_dimensions(active_attention_shape);
    wire select_second = SECOND_MATRIX && !command_attention && (KEY_VALUE_MODE ? matrix_index != 0 : matrix_index[0]);
    wire command_scales = command_attention ||
        (KEY_VALUE_MODE ? matrix_index == 0 || matrix_index == 2'd3 : !CHUNK_MODE || matrix_index == 2'd2);
    wire use_scales = active_scales;
    wire use_second = SECOND_MATRIX && active_second_matrix;
    wire [10:0] last_row = use_attention ? (active_attention_window ? 11'd15 : active_dimensions[30:20] - 1'b1) :
                            use_second ? 11'(SECOND_ROWS - 1) : 11'(ROWS - 1);
    wire [10:0] columns = use_attention ? active_dimensions[19:9] :
                           use_second ? 11'(SECOND_COLUMNS) : 11'(COLUMNS);
    wire [8:0] packed_bytes = use_attention ? active_dimensions[8:0] :
                              use_second ? 9'(SECOND_ROW_BYTES) : 9'(ROW_BYTES);
    wire [9:0] rounded_row_bytes = {1'b0, packed_bytes} + 10'd3;
    wire [BYTE_BITS-1:0] chunk_offset = !CHUNK_MODE || command_attention ? '0 :
        matrix_index[1] ? byte_index_t'(2 * ROW_BYTES) : matrix_index[0] ? byte_index_t'(ROW_BYTES) : '0;
    wire [BYTE_BITS-1:0] second_chunk_offset = !KEY_VALUE_MODE || !matrix_index[1] ? '0 :
        matrix_index[0] ? byte_index_t'(2 * SECOND_ROW_BYTES) : byte_index_t'(SECOND_ROW_BYTES);
    wire [BYTE_BITS-1:0] payload_base = RAW99_DESCRIPTOR ? byte_index_t'(descriptor_payload_byte) :
        (select_second ? byte_index_t'(SECOND_PAYLOAD_BYTE) : byte_index_t'(PAYLOAD_BYTE));
    wire [BYTE_BITS-1:0] scales_base = RAW99_DESCRIPTOR ? byte_index_t'(descriptor_scales_byte) :
        (select_second ? byte_index_t'(SECOND_SCALES_BYTE) : byte_index_t'(SCALES_BYTE));
    wire [BYTE_BITS:0] first_payload = {1'b0, payload_base} +
        {1'b0, select_second ? second_chunk_offset : chunk_offset};
    wire [BYTE_BITS:0] payload_span = command_attention ?
        (attention_window ? (BYTE_BITS+1)'({command_dimensions[8:0], 4'b0}) : attention_span(attention_shape)) : (BYTE_BITS+1)'(select_second ?
        (SECOND_ROWS - 1) * SECOND_ROW_STRIDE + SECOND_ROW_BYTES : (ROWS - 1) * ROW_STRIDE + ROW_BYTES);
    wire [BYTE_BITS:0] scale_span = command_attention ?
        (attention_window ? (BYTE_BITS+1)'(32) : (BYTE_BITS+1)'({command_dimensions[30:20], 1'b0})) :
                                   (BYTE_BITS+1)'(select_second ? SECOND_ROWS * 2 : ROWS * 2);
    wire invalid_descriptor = RAW99_DESCRIPTOR &&
        (payload_base < byte_index_t'(284328) || scales_base < byte_index_t'(284328) ||
         first_payload + payload_span > (BYTE_BITS+1)'(1544596) ||
         {1'b0, scales_base} + scale_span > (BYTE_BITS+1)'(1544596));
    wire illegal_index = (command_attention && (attention_shape > 5 || matrix_index != 0)) ||
                         (!SECOND_MATRIX && !CHUNK_MODE && matrix_index != 2'd0) ||
                         (SECOND_MATRIX && !KEY_VALUE_MODE && matrix_index[1]) ||
                         (CHUNK_MODE && (&matrix_index)) || peak_q16 > 32'h80000000 || invalid_descriptor;
    wire begin_matrix = accept_command && !illegal_index;
    wire [BYTE_BITS-1:0] group_bytes = use_attention ? byte_index_t'({packed_bytes, 3'b0}) :
        use_second ? byte_index_t'(8 * SECOND_ROW_STRIDE) : byte_index_t'(8 * ROW_STRIDE);
    wire [1:0] scale_skip = RAW99_DESCRIPTOR ? scales_group[1:0] : 2'(SCALE_SKIP);
    wire [7:0] active_scale_mask = RAW99_DESCRIPTOR ? (scale_skip == 0 ? 8'h0f : 8'h1f) : SCALE_MASK;
    wire scales_complete = (captured & active_scale_mask) == active_scale_mask;
    wire submit_scale = scale_valid && scale_ready;
    wire next_group = !abort && submit_scale && emit_lane == 7 && issued_rows != last_row;
    wire scale_error = |bad_scale;
    wire fetching = !reset && !abort && owns_rom && (phase == SCALES || phase == WEIGHTS) &&
                    !(phase == WEIGHTS && tile_valid && tile_error);
    wire abort_command = abort && !idle && phase != DRAIN && (phase != EMIT || submit_scale);

    function automatic bit valid_matrix(input int rows, cols, stride, payload, scales);
        return rows >= 8 && rows % 8 == 0 && rows <= 2047 && cols >= 1 && cols <= 2047 &&
               (RAW99_DESCRIPTOR || (payload >= 0 && scales >= 0 && payload <= 4 * BANKS * 4096 - rows * stride &&
                                     scales <= 4 * BANKS * 4096 - rows * 2));
    endfunction

    if (BANK_BITS < 1 || BANK_BITS > 6 || !valid_matrix(ROWS, COLUMNS, ROW_STRIDE, PAYLOAD_BYTE, SCALES_BYTE))
        initial $fatal(1, "Invalid first recurrent matrix configuration");
    if (RAW99_DESCRIPTOR && !READ_AHEAD)
        initial $fatal(1, "Raw99 virtual descriptors require the multi-tier requester");
    if (W14_ATTENTION && !RAW99_DESCRIPTOR)
        initial $fatal(1, "Runtime attention shapes require raw99 descriptors");
    if (SECOND_MATRIX && (!valid_matrix(SECOND_ROWS, SECOND_COLUMNS, SECOND_ROW_STRIDE,
                                       SECOND_PAYLOAD_BYTE, SECOND_SCALES_BYTE) ||
                          (!RAW99_DESCRIPTOR && SECOND_SCALES_BYTE % 4 != SCALE_SKIP)))
        initial $fatal(1, "Invalid second recurrent matrix configuration or scale alignment");
    if ((PAYLOAD_CHUNKS != 1 && !CHUNK_MODE) || (CHUNK_MODE && (SECOND_MATRIX || COLUMNS % 5 != 0)))
        initial $fatal(1, "Chunk mode needs three byte-aligned segments of one physical row");
    if (SECOND_PAYLOAD_CHUNKS != 1 && (!KEY_VALUE_MODE || SECOND_COLUMNS % 5 != 0))
        initial $fatal(1, "The second matrix must use one or three byte-aligned segments");

    // The ROM can change owner after every read and result has drained.
    // An unacknowledged completion does not keep the ROM reserved.
    assign idle = phase == IDLE || phase == DONE;
    assign start_ready = !reset && owns_rom && phase == IDLE;
    assign fetching_scales = phase == SCALES;
    assign act_ready = !abort && phase == WEIGHTS && tile_act_ready;
    assign scale_valid = !reset && phase == EMIT && tile_valid;
    assign scale_dot = $signed(dots[emit_lane][23:0]);
    assign scale_q24 = use_scales ? row_scales[emit_lane] : '0;
    assign result_valid = !reset && !idle && scaled_valid;
    assign scaled_ready = !reset && !idle && result_ready;
    assign result_q16 = scaled_q16;
    assign result_saturated = scaled_saturated;
    assign result_row = retired_rows;
    assign done_valid = !reset && phase == DONE;
    assign tile_take = (phase == WEIGHTS && tile_valid && tile_error) || (submit_scale && emit_lane == 7);

    wire [255:0] packet_bits = packets;
    assign scale_halves = packet_bits[{3'b0, scale_skip, 3'b0} +: 128];
    for (genvar lane = 0; lane < 8; ++lane) begin : matrix_row
        wire [BYTE_BITS-1:0] attention_offset = active_attention_shape == 4 ? byte_index_t'(lane * 7) :
            active_attention_shape == 5 ? byte_index_t'(lane * 13) : byte_index_t'(lane * 52);
        wire [BYTE_BITS-1:0] row_offset = use_attention ? attention_offset :
            use_second ? byte_index_t'(lane * SECOND_ROW_STRIDE) : byte_index_t'(lane * ROW_STRIDE);
        assign row_start[lane] = payload_group + row_offset;
        assign first_skip[lane] = row_start[lane][1:0];
        logic [23:0] converted_scale;
        w8_weight_scale_q24 scale_decode (
            .fp32(1'b0), .ieee_bits({16'b0, scale_halves[lane]}),
            .scale_q24(converted_scale), .range_error(bad_scale[lane])
        );
        always_ff @(posedge clk)
            if (!reset && phase == SCALES && scales_complete) row_scales[lane] <= converted_scale;
    end

    if (!RAW99_DESCRIPTOR && ROTATE_STRIPE && BANK_BITS != 5)
        initial $fatal(1, "The programmed bank rotation requires a 32-bank stripe");

    if (READ_AHEAD) begin : prefetched_rows
        logic [7:0][WORD_BITS-1:0] initial_cursor;
        logic [7:0][6:0] initial_words;
        wire scale_init = begin_matrix || next_group;
        wire weight_init = !abort && phase == TILE_START && tile_start_ready;
        wire [7:0] initial_scale_mask = RAW99_DESCRIPTOR && begin_matrix ?
            (scales_base[1:0] == 0 ? 8'h0f : 8'h1f) : active_scale_mask;
        for (genvar lane = 0; lane < 8; ++lane) begin : descriptor
            assign initial_cursor[lane] = weight_init ? row_start[lane][BYTE_BITS-1:2] :
                (begin_matrix ? scales_base[BYTE_BITS-1:2] :
                 scales_group[BYTE_BITS-1:2] + word_index_t'(4)) + word_index_t'(lane);
            assign initial_words[lane] = weight_init ? 7'((rounded_row_bytes + {8'b0, first_skip[lane]}) >> 2) :
                                         initial_scale_mask[lane] ? 7'd1 : 7'd0;
        end
        w14_x32_read_ahead #(
            .BANK_BITS(BANK_BITS), .STREAM_DEPTH(PREFETCH_DEPTH), .ROTATE_STRIPE(ROTATE_STRIPE),
            .RAW99_BULK(RAW99_DESCRIPTOR), .RAW99_GROUPED(RAW99_GROUPED)
        ) readers (
            .clk, .reset, .initialize(scale_init || weight_init),
            .fetching,
            .stream(phase == WEIGHTS), .initial_cursor, .initial_words, .take(raw_ready),
            .pending, .captured, .packet(packets), .exhausted(no_more_words),
            .rom_want, .rom_credit, .reserved(bank_reserved), .rom_address, .rom_start, .rom_valid, .rom_word
        );
    end else begin : direct_rows
        word_index_t cursor [8];
        logic [7:0][6:0] words_left;
        logic [BANK_BITS-1:0] lane_bank [8];
        logic [BANKS-1:0][7:0] bank_selected, bank_matches;
        logic [GROUPS-1:0][31:0] group_word;
        assign no_more_words = words_left == 0;
        // Each bank gives priority to the lowest eligible lane. A reservation
        // holds through direct capture because its lane cursor stays in place.
        for (genvar bank = 0; bank < BANKS; bank++) begin : by_bank
            logic [7:0] eligible;
            assign bank_reserved[bank] = |(bank_matches[bank] & pending);
            assign rom_want[bank] = |bank_selected[bank];
            assign rom_credit[bank] = !reset && (bank_reserved[bank] || rom_want[bank]);
            for (genvar lane = 0; lane < 8; lane++) begin : candidate
                assign bank_matches[bank][lane] = lane_bank[lane] == BANK_BITS'(bank);
                assign eligible[lane] = bank_matches[bank][lane] && !captured[lane] && words_left[lane] != 0;
                wire wins;
                if (lane == 0) assign wins = eligible[lane];
                else assign wins = eligible[lane] && !(|eligible[lane-1:0]);
                assign bank_selected[bank][lane] = fetching && !bank_reserved[bank] && wins;
            end
            always_comb begin
                rom_address[bank] = '0;
                for (integer lane = 0; lane < 8; lane++)
                    rom_address[bank] |= {12{bank_selected[bank][lane]}} & cursor[lane][WORD_BITS-1:BANK_BITS];
            end
        end

        // Keep the physical phase controls stable while requests are in flight.
        // With the fabric's one launch per group and a common capture latency,
        // at most one bank in a group can supply data on each cycle.
        for (genvar group = 0; group < GROUPS; group++) begin : by_group
            localparam int FIRST = group * BANKS_PER_GROUP;
            always_comb begin
                group_word[group] = '0;
                for (integer member = 0; member < BANKS_PER_GROUP; member++)
                    group_word[group] |= {32{rom_valid[FIRST + member]}} & rom_word[FIRST + member];
            end
`ifndef SYNTHESIS
            always_ff @(posedge clk)
                if (!reset) assert ($onehot0(rom_valid[FIRST +: BANKS_PER_GROUP]))
                    else $fatal(1, "Overlapping captures in a recurrent ROM group");
`endif
        end

        for (genvar lane = 0; lane < 8; lane++) begin : lane_slots
            assign lane_bank[lane] = cursor[lane][BANK_BITS-1:0] +
                                     (ROTATE_STRIPE ? cursor[lane][BANK_BITS +: BANK_BITS] : '0);
            logic [BANKS-1:0] grants, returns;
            logic [31:0] captured_word;
            for (genvar bank = 0; bank < BANKS; bank++) begin : bank_event
                assign grants[bank] = rom_start[bank] && bank_selected[bank][lane];
                assign returns[bank] = rom_valid[bank] && bank_matches[bank][lane];
            end
            wire granted = |grants;
            wire returned = pending[lane] && (|returns);
            if (GROUPS == 1) assign captured_word = group_word[0];
            else assign captured_word = group_word[lane_bank[lane][BANK_BITS-1:GROUP_BITS]];

            always_ff @(posedge clk) begin
                if (reset) begin
                    pending[lane] <= 0;
                    captured[lane] <= 0;
                    words_left[lane] <= 0;
                end else if (begin_matrix || next_group) begin
                    cursor[lane] <= (begin_matrix ? scales_base[BYTE_BITS-1:2] :
                        scales_group[BYTE_BITS-1:2] + word_index_t'(4)) + word_index_t'(lane);
                    pending[lane] <= 0;
                    captured[lane] <= 0;
                    words_left[lane] <= lane < SCALE_WORDS ? 7'd1 : 7'd0;
                end else if (!abort && phase == TILE_START && tile_start_ready) begin
                    cursor[lane] <= row_start[lane][BYTE_BITS-1:2];
                    captured[lane] <= 0;
                    words_left[lane] <= 7'((rounded_row_bytes + {8'b0, first_skip[lane]}) >> 2);
                end else if (phase == SCALES || phase == WEIGHTS || phase == DRAIN) begin
                    if (granted) pending[lane] <= 1;
                    if (returned) begin
                        pending[lane] <= 0;
                        captured[lane] <= 1;
                        packets[lane] <= captured_word;
                        cursor[lane] <= cursor[lane] + 1'b1;
                        words_left[lane] <= words_left[lane] - 1'b1;
                    end else if (phase == WEIGHTS && raw_ready[lane]) captured[lane] <= 0;
                end
            end
        end
    end

    w14_x32_ternary_rows #(.REGISTERED_WORD_READY(REGISTERED_WORD_READY)) tile (
        .clk, .reset(reset || (phase == DRAIN && done_error)),
        .start_valid(!abort && phase == TILE_START), .start_ready(tile_start_ready),
        .columns, .packed_bytes, .first_skip,
        .raw_valid(phase == WEIGHTS ? captured : 8'b0), .raw_ready, .raw_word(packets),
        .act_valid(!abort && act_valid && phase == WEIGHTS), .act_ready(tile_act_ready), .activation,
        .done_valid(tile_valid), .done_ready(tile_take), .done_error(tile_error), .dot(dots)
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            done_error <= 0;
            issued_rows <= 0;
            retired_rows <= 0;
            active_second_matrix <= 0;
            active_scales <= 0;
            active_attention_shape <= 0;
            active_attention_window <= 0;
        end else begin
            if (result_valid && result_ready) retired_rows <= retired_rows + 1'b1;
            if (abort_command) begin
                done_error <= 1;
                if (submit_scale) issued_rows <= issued_rows + 1'b1;
                phase <= DRAIN;
            end else case (phase)
                // Invalid selections complete without starting ROM. The
                // descriptor is acquired only on the start handshake.
                IDLE: if (accept_command) begin
                    if (illegal_index) phase <= DONE;
                    else phase <= command_scales ? SCALES : TILE_START;
                    done_error <= illegal_index;
                    issued_rows <= 0;
                    retired_rows <= 0;
                    if (begin_matrix) begin
                        active_second_matrix <= select_second;
                        active_scales <= command_scales;
                        active_attention_shape <= command_attention ? attention_shape : 3'd0;
                        active_attention_window <= command_attention && attention_window;
                        scale_peak <= peak_q16;
                        payload_group <= first_payload[BYTE_BITS-1:0];
                        scales_group <= scales_base;
                    end
                end
                SCALES: if (scales_complete) begin
                    done_error <= scale_error;
                    phase <= scale_error ? DRAIN : TILE_START;
                end
                TILE_START: if (tile_start_ready) phase <= WEIGHTS;
                WEIGHTS: if (tile_valid) begin
                    done_error <= tile_error;
                    phase <= tile_error ? DRAIN : EMIT;
                    emit_lane <= 0;
                end
                EMIT: if (submit_scale) begin
                    issued_rows <= issued_rows + 1'b1;
                    emit_lane <= emit_lane + 1'b1;
                    if (emit_lane == 7) begin
                        payload_group <= payload_group + group_bytes;
                        scales_group <= scales_group + byte_index_t'(16);
                        if (issued_rows == last_row) phase <= DRAIN;
                        else phase <= use_scales ? SCALES : TILE_START;
                    end
                end
                DRAIN: if (retired_rows == issued_rows && pending == 0) phase <= DONE;
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
`ifndef SYNTHESIS
    always_ff @(posedge clk)
        if (!reset) begin
            assert (idle || owns_rom) else $fatal(1, "ROM ownership changed during a recurrent matrix");
            assert (!(|(rom_valid & ~bank_reserved))) else $fatal(1, "Unreserved recurrent ROM capture");
            assert (!(|(rom_start & ~rom_want))) else $fatal(1, "Unrequested recurrent ROM grant");
            if (phase == SCALES && scales_complete)
                assert (pending == 0) else $fatal(1, "A scale request remained in flight after its batch finished");
            if (phase == WEIGHTS && tile_valid && !tile_error)
                assert (pending == 0 && captured == 0 && no_more_words)
                    else $fatal(1, "The ternary tile finished before draining its full packed rows");
        end
`endif
endmodule
