// Quantize a live 32-, 64- or 256-channel Q16 vector in SRAM. The first pass finds the
// common absolute peak. The second pass uses the exact streaming divider.
module w14_sram_vector_int8 (
    input  logic clk, reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic [12:0] vector_base,
    input  logic [8:0] vector_length,
    input  logic source_packed,
    input  logic [31:0] source_peak_q16,
    input  logic [3:0] beat_index,
    output logic [15:0][7:0] activation,
    output logic [31:0] peak_q16,
    output logic done_valid, done_error,
    input  logic done_ready,
    output logic mem_req_valid,
    input  logic mem_req_ready,
    output logic [12:0] mem_addr,
    input  logic mem_resp_valid,
    output logic mem_resp_ready,
    input  logic mem_resp_error,
    input  logic [31:0] mem_read_data
);
    typedef enum logic [3:0] {IDLE, MAX_REQ, MAX_RESP, CODE_REQ, CODE_RESP, DRAIN, PACKED_REQ, PACKED_RESP, DONE} phase_t;
    phase_t phase;
    logic [12:0] base;
    logic [7:0] read_index, code_index, last_index;
    logic [127:0] packed_beats [16];
    logic quant_ready, code_valid;
    logic signed [7:0] code;
    wire take_response = mem_resp_valid && mem_resp_ready;
    wire read_fault = !reset && mem_resp_valid && mem_resp_error && (phase == MAX_RESP || phase == CODE_RESP);
    wire [31:0] magnitude = mem_read_data[31] ? -mem_read_data : mem_read_data;
    wire invalid_length = vector_length != 9'd32 && vector_length != 9'd64 && vector_length != 9'd256;
    wire [8:0] span = source_packed ? {2'd0, vector_length[8:2]} : vector_length;
    wire invalid_span = {1'b0, vector_base} + 14'(span) > 14'd7168;
    wire invalid = invalid_length || invalid_span || (source_packed && source_peak_q16 > 32'h80000000);

    assign start_ready = !reset && phase == IDLE;
    assign done_valid = !reset && phase == DONE;
    assign mem_req_valid = !reset && (phase == MAX_REQ || phase == CODE_REQ || phase == PACKED_REQ);
    assign mem_resp_ready = !reset && (phase == MAX_RESP || phase == PACKED_RESP ||
                                      (phase == CODE_RESP && (mem_resp_error || quant_ready)));
    assign mem_addr = base + {5'b0, read_index};
    assign activation = packed_beats[beat_index];

    w14_activation_quantize_stream divider (
        .clk, .reset(reset || phase == IDLE || read_fault),
        .value_valid(phase == CODE_RESP && mem_resp_valid && !mem_resp_error), .value_ready(quant_ready),
        .value_q16(mem_read_data), .peak_q16, .code_valid, .code_ready(1'b1), .code_i8(code)
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            peak_q16 <= 0;
            done_error <= 0;
            read_index <= 0;
            code_index <= 0;
        end else begin
            if (code_valid && !read_fault) begin
                packed_beats[code_index[7:4]][{code_index[3:0], 3'b0} +: 8] <= code;
                code_index <= code_index + 1'b1;
            end
            case (phase)
                IDLE: if (start_valid) begin
                    base <= vector_base;
                    last_index <= span[7:0] - 1'b1;
                    peak_q16 <= source_packed ? source_peak_q16 : 32'd0;
                    read_index <= 0;
                    code_index <= 0;
                    done_error <= invalid;
                    phase <= invalid ? DONE : source_packed ? PACKED_REQ : MAX_REQ;
                end
                MAX_REQ: if (mem_req_ready) phase <= MAX_RESP;
                MAX_RESP: if (take_response) begin
                    if (read_fault) begin
                        done_error <= 1;
                        phase <= DONE;
                    end else begin
                        if (magnitude > peak_q16) peak_q16 <= magnitude;
                        read_index <= read_index == last_index ? 8'd0 : read_index + 1'b1;
                        phase <= read_index == last_index ? CODE_REQ : MAX_REQ;
                    end
                end
                CODE_REQ: if (mem_req_ready) phase <= CODE_RESP;
                CODE_RESP: if (take_response) begin
                    if (read_fault) begin
                        done_error <= 1;
                        phase <= DONE;
                    end else begin
                        read_index <= read_index + 1'b1;
                        phase <= read_index == last_index ? DRAIN : CODE_REQ;
                    end
                end
                DRAIN: if (code_valid && code_index == last_index) phase <= DONE;
                PACKED_REQ: if (mem_req_ready) phase <= PACKED_RESP;
                PACKED_RESP: if (take_response) begin
                    done_error <= mem_resp_error;
                    if (mem_resp_error) phase <= DONE;
                    else begin
                        packed_beats[read_index[5:2]][{read_index[1:0], 5'd0} +: 32] <= mem_read_data;
                        read_index <= read_index + 1'b1;
                        phase <= read_index == last_index ? DONE : PACKED_REQ;
                    end
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
