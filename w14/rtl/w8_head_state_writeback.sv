// Requantize one 16×16 row-major Q16 WKV scratch tile into the W8 six-bit SRAM layout.
module w8_head_state_writeback #(
    parameter int SRAM_BANKS = 14,
    parameter bit SUPPORT_Q5 = 0,
    parameter bit PIPELINED_CODES = 0,
    parameter bit OVERLAP_TILE_READS = 0,
    localparam int ADDR_BITS = 10 + $clog2(SRAM_BANKS)
) (
    input  logic clk,
    input  logic reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic q5_state,
    input  logic [ADDR_BITS-1:0] scratch_base,
    input  logic [ADDR_BITS-1:0] state_base,
    output logic done_valid,
    input  logic done_ready,
    output logic done_error,
    output logic mem_req_valid,
    input  logic mem_req_ready,
    output logic [ADDR_BITS-1:0] mem_addr,
    output logic mem_write,
    output logic [31:0] mem_write_data,
    input  logic mem_resp_valid,
    output logic mem_resp_ready,
    input  logic mem_resp_error,
    input  logic [31:0] mem_read_data
);
    typedef enum logic [3:0] {IDLE, READ_TILE, RECEIVE_TILE, PACK_SCALE, RECEIVE_SCALE, QUANTIZE,
                              RECEIVE_CODE, WRITE_STATE, ACK_STATE, WRITE_SCALE, ACK_SCALE, DONE} phase_t;
    phase_t phase;
    logic [ADDR_BITS-1:0] scratch, state_out;
    logic [3:0] row, column;
    logic [4:0] codes_issued;
    logic [4:0] reads_issued;
    logic tile_read_pending;
    logic signed [31:0] values [16];
    logic [31:0] peak;
    logic [15:0] scale_bits, saved_even_scale, current_scale;
    logic [15:0] saved_even_tail;
    logic [39:0] scale_q24, current_scale_q24;
    logic [95:0] column_codes;
    logic [1:0] word_number;
    logic scale_req_ready, scale_valid, scale_error;
    logic code_req_ready, code_valid, code_error;
    logic signed [7:0] code;
    logic q5;

    wire [31:0] absolute = mem_read_data[31] ? ~mem_read_data + 1'b1 : mem_read_data;
    localparam int SRAM_WORDS = SRAM_BANKS * 1024;
    wire [ADDR_BITS-1:0] column_word = ADDR_BITS'(column) + ADDR_BITS'({column, 1'b0});
    wire [ADDR_BITS-1:0] pair_offset = ADDR_BITS'({column[3:1], 2'b0}) + ADDR_BITS'({column[3:1], 1'b0});
    wire [ADDR_BITS:0] state_words = SUPPORT_Q5 && q5_state ? (ADDR_BITS+1)'(48) : (ADDR_BITS+1)'(56);
    wire overlapping = ({1'b0, scratch_base} < {1'b0, state_base} + state_words) &&
                       ({1'b0, state_base} < {1'b0, scratch_base} + (ADDR_BITS+1)'(256));
    wire invalid_span = scratch_base > ADDR_BITS'(SRAM_WORDS - 256) ||
                        {1'b0, state_base} + state_words > (ADDR_BITS+1)'(SRAM_WORDS) || overlapping;
    wire [1:0] last_column_word = SUPPORT_Q5 && q5 && !column[0] ? 2'd1 : 2'd2;
    wire [95:0] stored_codes = SUPPORT_Q5 && q5 && column[0] ? {column_codes[79:0], saved_even_tail} : column_codes;
    wire [3:0] code_bits = SUPPORT_Q5 && q5 ? 4'd5 : 4'd6;
    wire code_request = phase == QUANTIZE && (!PIPELINED_CODES || !codes_issued[4]);
    wire code_retire = PIPELINED_CODES ? phase == QUANTIZE : phase == RECEIVE_CODE;
    wire [3:0] code_row = PIPELINED_CODES ? codes_issued[3:0] : row;
    wire [3:0] read_row = OVERLAP_TILE_READS ? reads_issued[3:0] : row;
    wire tile_retire = OVERLAP_TILE_READS ? phase == READ_TILE && tile_read_pending : phase == RECEIVE_TILE;
    // The scalar bridge may retire one response and accept the next word at the
    // same edge. A failed response suppresses the successor, so no drain is needed.
    wire tile_request = phase == READ_TILE && (!OVERLAP_TILE_READS ||
                        (!reads_issued[4] && (!tile_read_pending || (mem_resp_valid && !mem_resp_error))));
    wire tile_issued = tile_request && mem_req_ready;
    wire tile_received = tile_retire && mem_resp_valid;
    assign start_ready = !reset && phase == IDLE;
    assign done_valid = !reset && phase == DONE;
    assign mem_resp_ready = !reset && (tile_retire || phase == ACK_STATE || phase == ACK_SCALE);

    always_comb begin
        mem_req_valid = !reset && (tile_request || phase == WRITE_STATE || phase == WRITE_SCALE);
        mem_write = phase == WRITE_STATE || phase == WRITE_SCALE;
        mem_addr = 0;
        mem_write_data = 0;
        case (phase)
            READ_TILE: mem_addr = scratch + ADDR_BITS'({read_row, column});
            WRITE_STATE: begin
                mem_addr = state_out + ADDR_BITS'(word_number) + (SUPPORT_Q5 && q5 ?
                           pair_offset + (column[0] ? ADDR_BITS'(2) : 0) : column_word);
                mem_write_data = stored_codes[32*word_number +: 32];
            end
            WRITE_SCALE: begin
                mem_addr = state_out + (SUPPORT_Q5 && q5 ? pair_offset + ADDR_BITS'(5) :
                                        ADDR_BITS'(48) + ADDR_BITS'(column[3:1]));
                mem_write_data = {current_scale, saved_even_scale};
            end
            default: begin end
        endcase
    end

    w8_state_scale_pack scale_packer (
        .clk, .reset, .peak_valid(phase == PACK_SCALE), .peak_ready(scale_req_ready), .peak_q16(peak),
        .bits(code_bits), .scale_valid, .scale_ready(phase == RECEIVE_SCALE), .scale_fp16(scale_bits), .scale_q24,
        .format_error(scale_error)
    );

    if (PIPELINED_CODES) begin : pipelined_codes
        // A failed completion may leave younger rows in the code pipeline.
        wire flush_codes = phase == DONE && done_error;
        w8_state_code_quantize_stream code_quantizer (
            .clk, .reset(reset || flush_codes), .req_valid(code_request), .req_ready(code_req_ready), .value_q16(values[code_row]),
            .scale_q24(current_scale_q24), .bits(code_bits), .resp_valid(code_valid), .resp_ready(code_retire),
            .code, .precision_error(code_error)
        );
    end else begin : serialized_codes
        w8_state_code_quantize code_quantizer (
            .clk, .reset, .req_valid(code_request), .req_ready(code_req_ready), .value_q16(values[code_row]),
            .scale_q24(current_scale_q24), .bits(code_bits), .resp_valid(code_valid), .resp_ready(code_retire),
            .code, .precision_error(code_error)
        );
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            scratch <= 0;
            state_out <= 0;
            row <= 0;
            column <= 0;
            codes_issued <= 0;
            reads_issued <= 0;
            tile_read_pending <= 0;
            peak <= 0;
            current_scale <= 0;
            saved_even_scale <= 0;
            saved_even_tail <= 0;
            current_scale_q24 <= 0;
            column_codes <= 0;
            word_number <= 0;
            q5 <= 0;
            done_error <= 0;
        end else begin
            case (phase)
                IDLE: if (start_valid) begin
                    scratch <= scratch_base;
                    state_out <= state_base;
                    q5 <= SUPPORT_Q5 && q5_state;
                    row <= 0;
                    column <= 0;
                    peak <= 0;
                    done_error <= invalid_span;
                    phase <= invalid_span ? DONE : READ_TILE;
                end
                READ_TILE: if (!OVERLAP_TILE_READS && tile_issued) phase <= RECEIVE_TILE;
                RECEIVE_TILE: begin end
                PACK_SCALE: if (scale_req_ready) phase <= RECEIVE_SCALE;
                RECEIVE_SCALE: if (scale_valid) begin
                    if (scale_error) begin
                        done_error <= 1;
                        phase <= DONE;
                    end else begin
                        current_scale <= scale_bits;
                        current_scale_q24 <= scale_q24;
                        if (!column[0]) saved_even_scale <= scale_bits;
                        codes_issued <= 0;
                        phase <= QUANTIZE;
                    end
                end
                QUANTIZE: if (code_request && code_req_ready) begin
                    if (PIPELINED_CODES) codes_issued <= codes_issued + 1'b1;
                    else phase <= RECEIVE_CODE;
                end
                RECEIVE_CODE: begin end
                WRITE_STATE: if (mem_req_ready) phase <= ACK_STATE;
                ACK_STATE: if (mem_resp_valid) begin
                    if (mem_resp_error) begin
                        done_error <= 1;
                        phase <= DONE;
                    end else if (word_number != last_column_word) begin
                        word_number <= word_number + 1'b1;
                        phase <= WRITE_STATE;
                    end else if (column[0]) begin
                        phase <= WRITE_SCALE;
                    end else begin
                        if (SUPPORT_Q5 && q5) saved_even_tail <= column_codes[79:64];
                        column <= column + 1'b1;
                        peak <= 0;
                        phase <= READ_TILE;
                    end
                end
                WRITE_SCALE: if (mem_req_ready) phase <= ACK_SCALE;
                ACK_SCALE: if (mem_resp_valid) begin
                    if (mem_resp_error) begin
                        done_error <= 1;
                        phase <= DONE;
                    end else if (column == 15) begin
                        phase <= DONE;
                    end else begin
                        column <= column + 1'b1;
                        peak <= 0;
                        phase <= READ_TILE;
                    end
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
            if (OVERLAP_TILE_READS) begin
                if (phase == READ_TILE) begin
                    if (tile_issued) reads_issued <= reads_issued + 1'b1;
                    tile_read_pending <= tile_issued || (tile_read_pending && !tile_received);
                end else begin
                    reads_issued <= 0;
                    tile_read_pending <= 0;
                end
            end
            if (tile_received) begin
                if (mem_resp_error) begin
                    done_error <= 1;
                    phase <= DONE;
                end else begin
                    values[row] <= $signed(mem_read_data);
                    if (absolute > peak) peak <= absolute;
                    row <= row + 1'b1;
                    phase <= row == 15 ? PACK_SCALE : READ_TILE;
                end
            end
            // In the pipelined variant, row tracks retires and codes_issued tracks offers.
            if (code_retire && code_valid) begin
                if (code_error) begin
                    done_error <= 1;
                    phase <= DONE;
                end else begin
                    if (SUPPORT_Q5 && q5) column_codes[5*row +: 5] <= code[4:0];
                    else column_codes[6*row +: 6] <= code[5:0];
                    row <= row + 1'b1;
                    word_number <= 0;
                    phase <= row == 15 ? WRITE_STATE : QUANTIZE;
                end
            end
        end
    end
endmodule
