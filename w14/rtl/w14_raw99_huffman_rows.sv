// Decode eight byte-aligned canonical Huffman rows from the shared raw99 ROM.
// Row offsets come from the matrix descriptor and its packed offset table.
module w14_raw99_huffman_rows #(
    parameter bit PAIR_WEIGHTS = 0
) (
    input  logic clk, reset, abort,
    input  logic start_valid,
    output logic start_ready,
    input  logic [15:0] row_symbols,
    input  logic [63:0] lengths,
    input  logic [7:0][20:0] row_begin, row_end,
    output logic [7:0] weight_valid,
    input  logic [7:0] weight_ready,
    output logic [7:0][3:0] weight_i4, next_weight_i4,
    output logic group_cancel, done_valid,
    input  logic done_ready,
    output logic done_error,
    output logic [218:0] prefetch_command,
    input  logic [272:0] prefetch_response
);
    localparam logic [20:0] BULK_FIRST_BYTE = 21'd284328;
    localparam logic [20:0] BULK_LIMIT_BYTE = 21'd1544596;
    typedef enum logic [2:0] {IDLE, TABLE, WAIT_TABLE, START_ROWS, DECODE, DRAIN, DONE} phase_t;
    phase_t phase;
    logic [15:0] symbols;
    logic [63:0] saved_lengths, code_length;
    logic [239:0] code_mask, code_bits;
    logic table_ready, table_valid, table_error, table_cached;
    logic [7:0] invalid_span, lane_done, capture_pending, captured, take;
    logic [7:0] lane_error;
    logic [7:0][18:0] initial_cursor;
    logic [7:0][6:0] initial_words;
    logic [7:0][31:0] packet;
    logic no_words_left;
    logic [15:0] overlong;
    wire invalid_symbols = row_symbols == 0 || (PAIR_WEIGHTS && row_symbols[0]);
    wire invalid_command = abort || (|invalid_span) || invalid_symbols || (PAIR_WEIGHTS && (|overlong));
    wire draining = phase == DRAIN || (phase == DECODE && (abort || (|lane_error)));

    for (genvar code = 0; code < 16; ++code) begin : pair_limit
        assign overlong[code] = lengths[4*code +: 4] > 4'd8;
    end

    assign start_ready = !reset && phase == IDLE;
    assign done_valid = !reset && phase == DONE;
    // Cancellation invalidates the entire group, including weights already
    // accepted. Outstanding ROM responses drain before error completion.
    assign group_cancel = !reset && draining;

    w8_huffman_table codebook (
        .clk, .reset, .req_valid(phase == TABLE && !abort), .req_ready(table_ready),
        .lengths(saved_lengths), .table_valid, .table_ready(phase == WAIT_TABLE),
        .table_error, .prefix_mask(code_mask), .prefix_code(code_bits), .prefix_length(code_length)
    );

    assign prefetch_command = {phase == START_ROWS, phase == DECODE && !draining, 1'b1,
                               initial_cursor, initial_words, take};
    assign {no_words_left, capture_pending, captured, packet} = prefetch_response;

    for (genvar lane = 0; lane < 8; ++lane) begin : decode_lane
        logic [1:0] byte_index;
        logic [8:0] bytes_left;
        logic decoder_byte_ready, symbol_valid, row_done, trailing_byte;
        logic [3:0] symbol, next_symbol;
        wire [20:0] final_byte = row_end[lane] - 1'b1;
        wire [19:0] word_count = {1'b0, final_byte[20:2]} - {1'b0, row_begin[lane][20:2]} + 20'd1;
        wire active = !reset && phase == DECODE && !draining && !lane_done[lane];
        wire byte_valid = active && bytes_left != 0 && captured[lane];
        wire byte_taken = byte_valid && decoder_byte_ready;
        wire truncated = !row_done && !symbol_valid &&
            (bytes_left == 0 || (byte_valid && !decoder_byte_ready));

        assign invalid_span[lane] = row_begin[lane] < BULK_FIRST_BYTE ||
            row_end[lane] > BULK_LIMIT_BYTE || row_end[lane] <= row_begin[lane] || word_count > 127;
        assign weight_valid[lane] = active && symbol_valid;
        assign weight_i4[lane] = symbol ^ 4'h8;
        assign next_weight_i4[lane] = PAIR_WEIGHTS ? next_symbol ^ 4'h8 : 4'd0;
        assign take[lane] = captured[lane] && (draining || (phase == DECODE &&
            (lane_done[lane] || (byte_taken && (byte_index == 3 || bytes_left == 1)))));

        if (PAIR_WEIGHTS) begin : paired
            w14_huffman_pair_decoder decoder (
                .clk, .reset, .start_row(phase == START_ROWS), .row_symbols(symbols),
                .prefix_mask(code_mask), .prefix_code(code_bits), .prefix_length(code_length),
                .byte_valid, .byte_ready(decoder_byte_ready), .byte_data(packet[lane][byte_index*8 +: 8]),
                .symbol_valid, .symbol_ready(active && weight_ready[lane]), .symbol, .next_symbol,
                .row_done, .trailing_byte
            );
        end else begin : single
            assign next_symbol = '0;
            int4_stream_decoder decoder (
                .clk, .reset, .start_row(phase == START_ROWS), .raw_mode(1'b0), .row_symbols(symbols),
                .prefix_mask(code_mask), .prefix_code(code_bits), .prefix_length(code_length),
                .byte_valid, .byte_ready(decoder_byte_ready), .byte_data(packet[lane][byte_index*8 +: 8]),
                .symbol_valid, .symbol_ready(active && weight_ready[lane]), .symbol, .row_done, .trailing_byte
            );
        end

        always_ff @(posedge clk) begin
            if (reset) begin
                lane_done[lane] <= 1'b0;
                lane_error[lane] <= 1'b0;
            end else if (phase == IDLE && start_valid) begin
                initial_cursor[lane] <= row_begin[lane][20:2];
                initial_words[lane] <= 7'(word_count);
                byte_index <= row_begin[lane][1:0];
                bytes_left <= 9'(row_end[lane] - row_begin[lane]);
                lane_done[lane] <= 1'b0;
                lane_error[lane] <= 1'b0;
            end else if (active) begin
                if (byte_taken) begin
                    byte_index <= byte_index + 1'b1;
                    bytes_left <= bytes_left - 1'b1;
                end
                if (row_done || truncated) begin
                    lane_done[lane] <= 1'b1;
                    lane_error[lane] <= truncated || bytes_left != 0 || trailing_byte;
                end
            end
        end
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            done_error <= 1'b0;
            table_cached <= 1'b0;
        end else begin
            case (phase)
                IDLE: if (start_valid) begin
                    symbols <= row_symbols;
                    done_error <= invalid_command;
                    if (invalid_command) phase <= DONE;
                    else if (table_cached && saved_lengths == lengths) phase <= START_ROWS;
                    else begin
                        saved_lengths <= lengths;
                        table_cached <= 1'b0;
                        phase <= TABLE;
                    end
                end
                TABLE: if (abort) begin
                    done_error <= 1'b1;
                    phase <= DONE;
                end else if (table_ready) phase <= WAIT_TABLE;
                WAIT_TABLE: if (table_valid) begin
                    done_error <= table_error || abort;
                    table_cached <= !table_error;
                    phase <= table_error || abort ? DONE : START_ROWS;
                end
                START_ROWS: begin
                    done_error <= abort;
                    phase <= abort ? DONE : DECODE;
                end
                DECODE: if (abort || (|lane_error)) begin
                    done_error <= 1'b1;
                    phase <= DRAIN;
                end else if ((&lane_done) && no_words_left && capture_pending == 0 && captured == 0) begin
                    phase <= DONE;
                end
                DRAIN: if (capture_pending == 0 && captured == 0) phase <= DONE;
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
