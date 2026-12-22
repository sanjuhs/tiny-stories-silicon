// Fetch the code lengths, offsets and FP16 scales for eight consecutive
// Huffman rows. The payload offsets are relative 24-bit byte positions.
module w14_raw99_huffman_group_meta (
    input  logic clk, reset, abort,
    input  logic start_valid,
    output logic start_ready,
    input  logic [10:0] rows, first_row,
    input  logic [20:0] lengths_byte, offsets_byte, scales_byte, payload_byte, payload_bytes,
    output logic done_valid, done_error,
    input  logic done_ready,
    output logic [63:0] lengths,
    output logic [7:0][20:0] row_begin, row_end,
    output logic [7:0][23:0] row_scale_q24,
    output logic [218:0] prefetch_command,
    input  logic [272:0] prefetch_response
);
    typedef enum logic [3:0] {
        IDLE, START_LENGTHS, LOAD_LENGTHS, START_OFFSETS, LOAD_OFFSETS,
        START_SCALES, LOAD_SCALES, VALIDATE, DRAIN, DONE
    } phase_t;
    phase_t phase;
    logic [20:0] saved_lengths, saved_offsets, saved_scales, saved_payload, saved_payload_bytes;
    logic [20:0] cached_lengths;
    logic lengths_cached, initial_group, final_group;
    logic [6:0] burst_bytes;
    logic [20:0] burst_addr;
    logic [7:0][18:0] cursor;
    logic [7:0][6:0] words;
    logic [7:0] want_lane, pending, captured, scale_error, row_error;
    logic [7:0][31:0] packet;
    logic [127:0] scale_bits;
    logic [8:0][23:0] offsets;

    localparam logic [21:0] BULK_FIRST = 22'd284328;
    localparam logic [21:0] BULK_END = 22'd1544596;

    function automatic logic outside_bulk(input logic [20:0] addr, count);
        return {1'b0, addr} < BULK_FIRST || {1'b0, addr} + {1'b0, count} > BULK_END;
    endfunction

    wire [11:0] after_group = {1'b0, first_row} + 12'd8;
    wire last_group = after_group == {1'b0, rows};
    wire [20:0] offset_displacement = 21'(first_row) * 21'd3;
    wire invalid = rows[2:0] != 0 || first_row[2:0] != 0 || after_group > {1'b0, rows} || payload_bytes == 0 ||
        outside_bulk(lengths_byte, 21'd8) || outside_bulk(offsets_byte, 21'(rows) * 21'd3) ||
        outside_bulk(scales_byte, 21'(rows) << 1) || outside_bulk(payload_byte, payload_bytes);
    wire initialize = phase == START_LENGTHS || phase == START_OFFSETS || phase == START_SCALES;
    wire fetching = !abort && (phase == LOAD_LENGTHS || phase == LOAD_OFFSETS || phase == LOAD_SCALES);
    wire abort_burst = abort && phase != IDLE && phase != DONE && phase != DRAIN;
    wire burst_done = (captured & want_lane) == want_lane;
    wire [4:0] burst_words = 5'(({2'b0, burst_bytes} + 9'(burst_addr[1:0]) + 9'd3) >> 2);
    wire [255:0] aligned = packet >> {burst_addr[1:0], 3'b0};

    assign start_ready = !reset && phase == IDLE;
    assign done_valid = !reset && phase == DONE;

    always_comb begin
        burst_addr = saved_scales;
        burst_bytes = 7'd16;
        if (phase == START_OFFSETS || phase == LOAD_OFFSETS) begin
            burst_addr = saved_offsets;
            burst_bytes = final_group ? 7'd24 : 7'd27;
        end else if (phase == START_LENGTHS || phase == LOAD_LENGTHS) begin
            burst_addr = saved_lengths;
            burst_bytes = 7'd8;
        end
    end

    for (genvar lane = 0; lane < 8; ++lane) begin : metadata_lane
        assign want_lane[lane] = burst_words > 5'(lane);
        assign cursor[lane] = burst_addr[20:2] + 19'(lane);
        assign words[lane] = {6'b0, want_lane[lane]};
        wire [23:0] end_offset = final_group && lane == 7 ? {3'b0, saved_payload_bytes} : offsets[lane+1];
        assign row_begin[lane] = saved_payload + offsets[lane][20:0];
        assign row_end[lane] = saved_payload + end_offset[20:0];
        assign row_error[lane] = offsets[lane] >= end_offset || end_offset > {3'b0, saved_payload_bytes};
        w8_weight_scale_q24 convert (
            .fp32(1'b0), .ieee_bits({16'b0, scale_bits[16*lane +: 16]}),
            .scale_q24(row_scale_q24[lane]), .range_error(scale_error[lane])
        );
    end

    assign prefetch_command = {initialize, fetching, 1'b0, cursor, words, 8'd0};
    assign {pending, captured, packet} = prefetch_response[271:0];

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            lengths_cached <= 0;
            done_error <= 0;
        end else if (abort_burst) begin
            done_error <= 1;
            phase <= pending == 0 ? DONE : DRAIN;
        end else begin
            case (phase)
                IDLE: if (start_valid) begin
                    done_error <= invalid || abort;
                    saved_lengths <= lengths_byte;
                    saved_offsets <= offsets_byte + offset_displacement;
                    saved_scales <= scales_byte + (21'(first_row) << 1);
                    saved_payload <= payload_byte;
                    saved_payload_bytes <= payload_bytes;
                    initial_group <= first_row == 0;
                    final_group <= last_group;
                    if (invalid || abort) phase <= DONE;
                    else if (lengths_cached && cached_lengths == lengths_byte) phase <= START_OFFSETS;
                    else phase <= START_LENGTHS;
                end
                START_LENGTHS: phase <= LOAD_LENGTHS;
                LOAD_LENGTHS: if (burst_done) begin
                    for (int pair = 0; pair < 8; ++pair)
                        lengths[8*pair +: 8] <= {aligned[8*pair +: 4], aligned[8*pair+4 +: 4]};
                    cached_lengths <= saved_lengths;
                    lengths_cached <= 1;
                    phase <= START_OFFSETS;
                end
                START_OFFSETS: phase <= LOAD_OFFSETS;
                LOAD_OFFSETS: if (burst_done) begin
                    offsets <= aligned[215:0];
                    phase <= START_SCALES;
                end
                START_SCALES: phase <= LOAD_SCALES;
                LOAD_SCALES: if (burst_done) begin
                    scale_bits <= aligned[127:0];
                    phase <= VALIDATE;
                end
                VALIDATE: begin
                    done_error <= (|scale_error) || (|row_error) || (initial_group && offsets[0] != 0);
                    phase <= DONE;
                end
                DRAIN: if (pending == 0) phase <= DONE;
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
