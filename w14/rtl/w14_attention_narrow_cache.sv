// Apply the optional W1/G1 nonlinearity, then retain a compact INT8 vector
// and its exact peak for the sixteen second-projection windows.
module w14_attention_narrow_cache (
    input  logic clk, reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic [1:0] operation, // 0 identity, 1 tanh, 2 sigmoid
    input  logic [6:0] channels,
    input  logic [12:0] source_base, packed_base,
    output logic [31:0] peak_q16,
    output logic done_valid, done_error,
    input  logic done_ready,
    output logic mem_req_valid,
    input  logic mem_req_ready,
    output logic [12:0] mem_req_address,
    output logic mem_req_write,
    output logic [31:0] mem_req_data,
    input  logic mem_resp_valid,
    output logic mem_resp_ready,
    input  logic mem_resp_error,
    input  logic [31:0] mem_resp_data,
    output logic rom_req_valid,
    input  logic rom_req_ready,
    output logic [20:0] rom_address,
    input  logic rom_byte_valid,
    output logic rom_byte_ready,
    input  logic [7:0] rom_byte,
    input  logic rom_byte_error
);
    typedef enum logic [3:0] {IDLE, READ, RECEIVE, START_LOOKUP, LOOKUP, WRITE, WRITE_ACK,
                              START_PACK, PACK, DONE} phase_t;
    phase_t phase;
    logic [12:0] source, destination;
    logic [1:0] saved_operation;
    logic [6:0] length, index;
    logic signed [31:0] value, activated;
    logic pack_ready, pack_done, pack_error, pack_request, pack_write, pack_response;
    logic [13:0] pack_address;
    logic [31:0] pack_data;
    logic lookup_ready, lookup_valid, table_req, table_ready, table_valid, table_accept, table_error;
    logic [9:0] table_index;
    logic [31:0] table_data;
    wire packing = phase == PACK;
    wire stop_lookup = reset || (phase == DONE && done_error);
    wire invalid = operation == 3 || (channels != 32 && channels != 64) ||
                   ({1'b0, source_base} + 14'(channels) > 14'd7168) ||
                   ({1'b0, packed_base} + 14'(channels[6:2]) > 14'd7168);
    wire output_fault = table_valid && table_accept && table_error;

    assign start_ready = !reset && phase == IDLE;
    assign done_valid = !reset && phase == DONE;
    assign mem_req_valid = packing ? pack_request : !reset && (phase == READ || phase == WRITE);
    assign mem_req_address = packing ? pack_address[12:0] : source + 13'(index);
    assign mem_req_write = packing ? pack_write : phase == WRITE;
    assign mem_req_data = packing ? pack_data : value;
    assign mem_resp_ready = packing ? pack_response : !reset && (phase == RECEIVE || phase == WRITE_ACK);

    w8_activation_interp activation (
        .clk, .reset(stop_lookup), .input_valid(phase == START_LOOKUP), .input_ready(lookup_ready),
        .operation({1'b0, saved_operation == 2}), .input_q16(value),
        .table_req_valid(table_req), .table_req_ready(table_ready), .table_word_address(table_index),
        .table_resp_valid(table_valid && !table_error), .table_resp_ready(table_accept), .table_word_q16(table_data),
        .result_valid(lookup_valid), .result_ready(phase == LOOKUP), .result_q16(activated)
    );

    w8_rom_word_reader #(.ADDR_BITS(21)) table_reader (
        .clk, .reset(stop_lookup), .req_valid(table_req), .req_ready(table_ready),
        .table_base(21'd1537612), .word_index(table_index), .word_valid(table_valid),
        .word_ready(table_accept), .word_data(table_data), .word_error(table_error),
        .rom_req_valid, .rom_req_ready, .rom_address, .rom_byte_valid, .rom_byte_ready, .rom_byte, .rom_byte_error
    );

    w8_vector_quantize_sram pack (
        .clk, .reset, .start_valid(phase == START_PACK), .start_ready(pack_ready),
        .source({1'b0, source}), .destination({1'b0, destination}), .channels({5'd0, length}), .peak_q16,
        .done_valid(pack_done), .done_ready(packing), .done_error(pack_error),
        .mem_valid(pack_request), .mem_ready(packing && mem_req_ready), .mem_addr(pack_address),
        .mem_write(pack_write), .mem_data(pack_data), .mem_resp_valid(packing && mem_resp_valid),
        .mem_resp_ready(pack_response), .mem_resp_error, .mem_read_data(mem_resp_data)
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            done_error <= 0;
        end else begin
            case (phase)
                IDLE: if (start_valid) begin
                    source <= source_base;
                    destination <= packed_base;
                    length <= channels;
                    index <= 0;
                    saved_operation <= operation;
                    done_error <= invalid;
                    phase <= invalid ? DONE : operation == 0 ? START_PACK : READ;
                end
                READ: if (mem_req_ready) phase <= RECEIVE;
                RECEIVE: if (mem_resp_valid) begin
                    done_error <= mem_resp_error;
                    value <= mem_resp_data;
                    phase <= mem_resp_error ? DONE : START_LOOKUP;
                end
                START_LOOKUP: if (lookup_ready) phase <= LOOKUP;
                LOOKUP: if (output_fault) begin
                    done_error <= 1;
                    phase <= DONE;
                end else if (lookup_valid) begin
                    value <= activated;
                    phase <= WRITE;
                end
                WRITE: if (mem_req_ready) phase <= WRITE_ACK;
                WRITE_ACK: if (mem_resp_valid) begin
                    done_error <= mem_resp_error;
                    index <= index + 1'b1;
                    phase <= mem_resp_error ? DONE : index + 1'b1 == length ? START_PACK : READ;
                end
                START_PACK: if (pack_ready) phase <= PACK;
                PACK: if (pack_done) begin
                    done_error <= pack_error;
                    phase <= DONE;
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
