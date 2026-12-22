// Pack Q5/Q6 state from a row-major scratch tile and already accumulated column peaks.
// Two column slots let scale conversion, reads, code conversion and writes overlap.
// The SRAM returns at most one outstanding response and may replace it at retirement.
// The caller validates scratch/state spans and holds the scratch tile and peaks
// unchanged until completion.
module w14_wkv_pack_pipeline #(
    parameter int ADDR_BITS = 13
) (
    input  logic clk,
    input  logic reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic q5_state,
    input  logic [ADDR_BITS-1:0] scratch_base,
    input  logic [ADDR_BITS-1:0] state_base,
    input  logic [15:0][31:0] column_peaks,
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
    typedef enum logic [1:0] {IDLE, PACK, DONE} phase_t;
    phase_t phase;
    logic q5, faulted;
    logic [ADDR_BITS-1:0] scratch, state_out;
    logic [4:0] scale_issued, scale_columns, write_column;
    logic [8:0] read_words, code_words;
    logic [1:0] write_word;
    logic [1:0][39:0] scales_q24;
    logic [1:0][15:0] scales_fp16;
    logic [1:0][95:0] codes;
    logic [15:0] even_scale, even_tail;
    logic pending, pending_read, pending_slot, held_offer, held_write;
    logic scale_req_ready, scale_valid, scale_error;
    logic [15:0] scale_fp16;
    logic [39:0] scale_q24;
    logic code_req_ready, code_valid, code_error;
    logic signed [7:0] code;

    wire active = phase == PACK && !reset;
    wire reset_datapath = reset || (phase == DONE && done_error);
    wire [3:0] bits = q5 ? 4'd5 : 4'd6;
    wire scale_request = active && !faulted && scale_issued < 16;
    wire scale_retire = active && !faulted && scale_columns < write_column + 5'd2;
    wire code_request = active && !faulted && pending && pending_read && mem_resp_valid && !mem_resp_error;
    wire code_retire = active && !faulted;
    wire signed [31:0] response_q16 = mem_read_data;
    wire read_available = read_words[8:4] < scale_columns;
    wire write_available = write_column < code_words[8:4];
    wire transfer = mem_resp_valid && mem_resp_ready;
    wire issue_window = !pending || (transfer && !mem_resp_error);
    wire accept = mem_req_valid && mem_req_ready;
    wire odd = write_column[0];
    wire scale_word = write_word == 3;
    wire [1:0] last_word = odd ? 2'd3 : q5 ? 2'd1 : 2'd2;
    wire [5:0] column_offset = 6'(write_column[3:0]) * 6'd3;
    wire [5:0] pair_offset = {column_offset[5:1], 1'b0} - (odd ? 6'd2 : 6'd0);
    wire [95:0] column_data = q5 && odd ? {codes[1][79:0], even_tail} : codes[odd];

    if (ADDR_BITS < 9) initial $fatal(1, "Packed state and scratch need at least nine address bits");

    assign start_ready = !reset && phase == IDLE;
    assign done_valid = !reset && phase == DONE;
    assign mem_req_valid = active && issue_window &&
                           (held_offer || (!faulted && (read_available || write_available)));
    assign mem_write = held_offer ? held_write : write_available;
    assign mem_resp_ready = active && pending &&
                            (faulted || !pending_read || mem_resp_error || code_req_ready);

    always_comb begin
        if (mem_write) begin
            if (q5) mem_addr = state_out + ADDR_BITS'(pair_offset) + ADDR_BITS'(write_word) +
                               (odd ? ADDR_BITS'(2) : '0);
            else if (scale_word) mem_addr = state_out + ADDR_BITS'(48) + ADDR_BITS'(write_column[3:1]);
            else mem_addr = state_out + ADDR_BITS'(column_offset) + ADDR_BITS'(write_word);
        end else begin
            mem_addr = scratch + ADDR_BITS'({read_words[3:0], read_words[7:4]});
        end
    end
    always_comb begin
        mem_write_data = 0;
        if (mem_write) begin
            case (write_word)
                0: mem_write_data = column_data[31:0];
                1: mem_write_data = column_data[63:32];
                2: mem_write_data = column_data[95:64];
                3: mem_write_data = {scales_fp16[odd], even_scale};
            endcase
        end
    end

    w8_state_scale_pack scale (
        .clk, .reset(reset_datapath), .peak_valid(scale_request), .peak_ready(scale_req_ready),
        .peak_q16(column_peaks[scale_issued[3:0]]), .bits, .scale_valid,
        .scale_ready(scale_retire), .scale_fp16, .scale_q24, .format_error(scale_error)
    );
    w8_state_code_quantize_stream quantizer (
        .clk, .reset(reset_datapath), .req_valid(code_request), .req_ready(code_req_ready),
        .value_q16(response_q16), .scale_q24(scales_q24[pending_slot]), .bits,
        .resp_valid(code_valid), .resp_ready(code_retire), .code, .precision_error(code_error)
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            done_error <= 0;
            faulted <= 0;
            q5 <= 0;
            scratch <= 0;
            state_out <= 0;
            scale_issued <= 0;
            scale_columns <= 0;
            read_words <= 0;
            code_words <= 0;
            write_column <= 0;
            write_word <= 0;
            pending <= 0;
            pending_read <= 0;
            pending_slot <= 0;
            held_offer <= 0;
            held_write <= 0;
        end else begin
            case (phase)
                IDLE: if (start_valid) begin
                    phase <= PACK;
                    done_error <= 0;
                    faulted <= 0;
                    q5 <= q5_state;
                    scratch <= scratch_base;
                    state_out <= state_base;
                    scale_issued <= 0;
                    scale_columns <= 0;
                    read_words <= 0;
                    code_words <= 0;
                    write_column <= 0;
                    write_word <= 0;
                end
                PACK: begin
                    held_offer <= mem_req_valid && !mem_req_ready;
                    if (mem_req_valid) held_write <= mem_write;
                    if (accept) begin
                        pending <= 1;
                        pending_read <= !mem_write;
                        pending_slot <= read_words[4];
                        if (!mem_write) read_words <= read_words + 1'b1;
                        else if (write_word == last_word) begin
                            write_word <= 0;
                            write_column <= write_column + 1'b1;
                            if (!odd) begin
                                even_scale <= scales_fp16[0];
                                even_tail <= codes[0][79:64];
                            end
                        end else write_word <= write_word + 1'b1;
                    end else if (transfer) pending <= 0;
                    if (scale_request && scale_req_ready) scale_issued <= scale_issued + 1'b1;
                    if (scale_valid && scale_retire) begin
                        scales_fp16[scale_columns[0]] <= scale_fp16;
                        scales_q24[scale_columns[0]] <= scale_q24;
                        scale_columns <= scale_columns + 1'b1;
                    end
                    if (code_valid && code_retire) begin
                        if (q5) codes[code_words[4]][5*code_words[3:0] +: 5] <= code[4:0];
                        else codes[code_words[4]][6*code_words[3:0] +: 6] <= code[5:0];
                        code_words <= code_words + 1'b1;
                    end
                    if ((transfer && mem_resp_error) || (scale_valid && scale_retire && scale_error) ||
                        (code_valid && code_retire && code_error))
                        faulted <= 1;
                    if (!pending && !held_offer && (faulted || write_column == 16)) begin
                        done_error <= faulted;
                        phase <= DONE;
                    end
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
