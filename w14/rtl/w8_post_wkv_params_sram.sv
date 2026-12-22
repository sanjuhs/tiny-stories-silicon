// Decode one head's gamma, beta and bonus vectors into a reusable 48-word SRAM window.
// Serve indexed raw WKV, affine WKV, bonus or gate requests over the same SRAM port.
// G2 remains in the caller's selected 16-word Q16 slice. All SRAM addresses are words.
module w8_post_wkv_params_sram #(
    parameter int SRAM_BANKS = 16,
    localparam int ADDR_BITS = 10 + $clog2(SRAM_BANKS)
) (
    input  logic clk,
    input  logic reset,
    input  logic load_valid,
    output logic load_ready,
    input  logic [4:0] head_index,
    input  logic [ADDR_BITS-1:0] raw_base,
    input  logic [ADDR_BITS-1:0] parameter_base,
    input  logic [ADDR_BITS-1:0] g2_base,
    input  logic [2:0][17:0] rom_scale_bases,
    input  logic [2:0][17:0] rom_value_bases,
    output logic load_done_valid,
    input  logic load_done_ready,
    output logic load_error,

    input  logic read_valid,
    output logic read_ready,
    input  logic [1:0] read_kind, // raw, raw+gamma+beta, bonus, gate
    input  logic [3:0] read_index,
    output logic value_valid,
    input  logic value_ready,
    output logic signed [31:0] value_q16,
    output logic signed [31:0] gamma_q16,
    output logic signed [31:0] beta_q16,
    output logic value_error,

    output logic rom_valid,
    input  logic rom_ready,
    output logic [17:0] rom_address,
    input  logic rom_byte_valid,
    output logic rom_byte_ready,
    input  logic [7:0] rom_byte,
    input  logic rom_error,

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
    localparam logic [1:0] RAW = 0, AFFINE = 1, BONUS = 2, GATE = 3;
    localparam logic [ADDR_BITS:0] SRAM_WORDS = (ADDR_BITS+1)'(1024 * SRAM_BANKS);
    typedef enum logic [3:0] {
        IDLE, START_VECTOR, STREAM_VECTOR, WRITE_ACK, LOAD_DONE, AVAILABLE, READ_REQ, READ_ACK, READ_DONE
    } phase_t;
    phase_t phase;
    logic [1:0] table_index, fetch_kind, fetch_step;
    logic [3:0] saved_index;
    logic [8:0] head_offset;
    logic [ADDR_BITS-1:0] raw_address, parameter_address, g2_head_address, fetch_address;
    logic [2:0][17:0] scale_bases, value_bases;

    logic vector_start_ready, vector_valid, vector_done_valid, vector_error, vector_rom_valid, vector_rom_byte_ready;
    logic [10:0] vector_index;
    logic signed [31:0] decoded_q16;

    wire [ADDR_BITS:0] raw_limit = {1'b0, raw_base} + (ADDR_BITS+1)'(16);
    wire [ADDR_BITS:0] parameter_limit = {1'b0, parameter_base} + (ADDR_BITS+1)'(48);
    wire [ADDR_BITS:0] g2_limit = {1'b0, g2_base} + (ADDR_BITS+1)'(16);
    wire illegal_map = head_index >= 24 || raw_limit > SRAM_WORDS || parameter_limit > SRAM_WORDS ||
                       g2_limit > SRAM_WORDS ||
                       ({1'b0, raw_base} < parameter_limit && {1'b0, parameter_base} < raw_limit) ||
                       ({1'b0, raw_base} < g2_limit && {1'b0, g2_base} < raw_limit) ||
                       ({1'b0, parameter_base} < g2_limit && {1'b0, g2_base} < parameter_limit);
    wire streaming = phase == STREAM_VECTOR;
    wire fault_reset = reset || (phase == LOAD_DONE && load_error);

    assign load_ready = !reset && (phase == IDLE || phase == AVAILABLE);
    assign load_done_valid = !reset && phase == LOAD_DONE;
    assign read_ready = !reset && phase == AVAILABLE && !load_valid;
    assign value_valid = !reset && phase == READ_DONE;

    assign rom_valid = !reset && streaming && vector_rom_valid;
    assign rom_byte_ready = !reset && streaming && vector_rom_byte_ready;
    assign mem_req_valid = !reset && ((streaming && vector_valid) || phase == READ_REQ);
    assign mem_addr = streaming ? parameter_address + ADDR_BITS'({table_index, vector_index[3:0]}) : fetch_address;
    assign mem_write = streaming && vector_valid;
    assign mem_write_data = decoded_q16;
    assign mem_resp_ready = !reset && (phase == WRITE_ACK || phase == READ_ACK);

    w8_packed_vector_reader vectors (
        .clk, .reset(fault_reset), .start_valid(phase == START_VECTOR), .start_ready(vector_start_ready),
        .scale_base(scale_bases[table_index]), .value_base(value_bases[table_index]),
        .first_index({2'b0, head_offset}), .value_count(11'd16), .table_size(11'd384),
        .result_valid(vector_valid), .result_ready(streaming && mem_req_ready), .result_index(vector_index),
        .result_q16(decoded_q16), .done_valid(vector_done_valid), .done_ready(streaming), .done_error(vector_error),
        .rom_valid(vector_rom_valid), .rom_ready(streaming && rom_ready), .rom_address,
        .rom_byte_valid(streaming && rom_byte_valid), .rom_byte_ready(vector_rom_byte_ready), .rom_byte, .rom_error
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            table_index <= 0;
            fetch_kind <= RAW;
            fetch_step <= 0;
            saved_index <= 0;
            head_offset <= 0;
            raw_address <= 0;
            parameter_address <= 0;
            g2_head_address <= 0;
            fetch_address <= 0;
            scale_bases <= 0;
            value_bases <= 0;
            load_error <= 0;
            value_error <= 0;
            value_q16 <= 0;
            gamma_q16 <= 0;
            beta_q16 <= 0;
        end else begin
            case (phase)
                IDLE, AVAILABLE: begin
                    if (load_valid) begin
                        table_index <= 0;
                        load_error <= illegal_map;
                        head_offset <= {head_index, 4'b0};
                        raw_address <= raw_base;
                        parameter_address <= parameter_base;
                        g2_head_address <= g2_base;
                        scale_bases <= rom_scale_bases;
                        value_bases <= rom_value_bases;
                        phase <= illegal_map ? LOAD_DONE : START_VECTOR;
                    end else if (read_valid && read_ready) begin
                        fetch_kind <= read_kind;
                        fetch_step <= 0;
                        saved_index <= read_index;
                        value_error <= 0;
                        value_q16 <= 0;
                        gamma_q16 <= 0;
                        beta_q16 <= 0;
                        case (read_kind)
                            BONUS: fetch_address <= parameter_address + ADDR_BITS'(32) + ADDR_BITS'(read_index);
                            GATE: fetch_address <= g2_head_address + ADDR_BITS'(read_index);
                            default: fetch_address <= raw_address + ADDR_BITS'(read_index);
                        endcase
                        phase <= READ_REQ;
                    end
                end
                START_VECTOR: if (vector_start_ready) phase <= STREAM_VECTOR;
                STREAM_VECTOR: begin
                    if (vector_done_valid) begin
                        load_error <= vector_error;
                        if (vector_error || table_index == 2) phase <= LOAD_DONE;
                        else begin
                            table_index <= table_index + 1'b1;
                            phase <= START_VECTOR;
                        end
                    end else if (vector_valid && mem_req_ready) phase <= WRITE_ACK;
                end
                WRITE_ACK: if (mem_resp_valid) begin
                    load_error <= mem_resp_error;
                    phase <= mem_resp_error ? LOAD_DONE : STREAM_VECTOR;
                end
                LOAD_DONE: if (load_done_ready) phase <= load_error ? IDLE : AVAILABLE;
                READ_REQ: if (mem_req_ready) phase <= READ_ACK;
                READ_ACK: if (mem_resp_valid) begin
                    value_error <= mem_resp_error;
                    if (mem_resp_error) phase <= READ_DONE;
                    else begin
                        case (fetch_step)
                            0: value_q16 <= mem_read_data;
                            1: gamma_q16 <= mem_read_data;
                            default: beta_q16 <= mem_read_data;
                        endcase
                        if (fetch_kind == AFFINE && fetch_step < 2) begin
                            fetch_step <= fetch_step + 1'b1;
                            fetch_address <= parameter_address + ADDR_BITS'(saved_index) +
                                             (fetch_step == 1 ? ADDR_BITS'(16) : ADDR_BITS'(0));
                            phase <= READ_REQ;
                        end else phase <= READ_DONE;
                    end
                end
                READ_DONE: if (value_ready) phase <= AVAILABLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
