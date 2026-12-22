// Scan a Q16 vector for its peak and pack its nearest-even INT8 codes in SRAM.
module w8_vector_quantize_sram (
    input  logic clk,
    input  logic reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic [13:0] source,
    input  logic [13:0] destination,
    input  logic [11:0] channels,
    output logic [31:0] peak_q16,
    output logic done_valid,
    input  logic done_ready,
    output logic done_error,
    output logic mem_valid,
    input  logic mem_ready,
    output logic [13:0] mem_addr,
    output logic mem_write,
    output logic [31:0] mem_data,
    input  logic mem_resp_valid,
    output logic mem_resp_ready,
    input  logic mem_resp_error,
    input  logic [31:0] mem_read_data
);
    typedef enum logic [3:0] {IDLE, READ_VALUE, WAIT_VALUE, START_QUANTIZE, PACK_CODE,
                              WRITE_WORD, WAIT_WRITE, DONE} phase_t;
    phase_t phase;
    logic storing;
    logic [13:0] src, dst;
    logic [11:0] index, length;
    logic signed [31:0] sample;
    logic quant_ready, code_valid;
    logic signed [7:0] code;
    wire [14:0] end_src = {1'b0, source} + {3'b0, channels};
    wire [14:0] end_dst = {1'b0, destination} + {5'b0, channels[11:2]};
    wire overlaps = source != destination && {1'b0, source} < end_dst && {1'b0, destination} < end_src;
    wire bad_span = channels < 4 || channels > 1536 || channels[1:0] != 0 ||
                    end_src > 15'd16384 || end_dst > 15'd16384 || overlaps;
    wire [31:0] magnitude = mem_read_data[31] ? ~mem_read_data + 1'b1 : mem_read_data;
    wire last_value = index + 1'b1 == length;

    assign start_ready = !reset && phase == IDLE;
    assign done_valid = !reset && phase == DONE;
    assign mem_valid = !reset && (phase == READ_VALUE || phase == WRITE_WORD);
    assign mem_resp_ready = !reset && (phase == WAIT_VALUE || phase == WAIT_WRITE);
    assign mem_write = phase == WRITE_WORD;
    assign mem_addr = mem_write ? dst : src + {2'b0, index};

    w8_activation_quantize encoder (
        .clk, .reset, .value_valid(phase == START_QUANTIZE), .value_ready(quant_ready), .value_q16(sample), .peak_q16,
        .code_valid, .code_ready(phase == PACK_CODE), .code_i8(code)
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            storing <= 0;
            src <= 0;
            dst <= 0;
            index <= 0;
            length <= 0;
            sample <= 0;
            peak_q16 <= 0;
            mem_data <= 0;
            done_error <= 0;
        end else if (mem_resp_valid && mem_resp_ready && mem_resp_error) begin
            done_error <= 1;
            phase <= DONE;
        end else begin
            case (phase)
                IDLE: if (start_valid) begin
                    storing <= 0;
                    src <= source;
                    dst <= destination;
                    index <= 0;
                    length <= channels;
                    peak_q16 <= 0;
                    done_error <= bad_span;
                    phase <= bad_span ? DONE : READ_VALUE;
                end
                READ_VALUE: if (mem_ready) phase <= WAIT_VALUE;
                WAIT_VALUE: if (mem_resp_valid) begin
                    if (storing) begin
                        sample <= mem_read_data;
                        phase <= START_QUANTIZE;
                    end else begin
                        if (magnitude > peak_q16) peak_q16 <= magnitude;
                        phase <= READ_VALUE;
                        storing <= last_value;
                        index <= last_value ? 12'd0 : index + 1'b1;
                    end
                end
                START_QUANTIZE: if (quant_ready) phase <= PACK_CODE;
                PACK_CODE: if (code_valid) begin
                    mem_data <= {code, mem_data[31:8]};
                    if (index[1:0] == 3) begin
                        phase <= WRITE_WORD;
                    end else begin
                        index <= index + 1'b1;
                        phase <= READ_VALUE;
                    end
                end
                WRITE_WORD: if (mem_ready) phase <= WAIT_WRITE;
                WAIT_WRITE: if (mem_resp_valid) begin
                    dst <= dst + 1'b1;
                    index <= index + 1'b1;
                    phase <= last_value ? DONE : READ_VALUE;
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
