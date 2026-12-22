// Store block zero's token-wide first value in Q8 and restore one head for
// later blocks. The Q8 scale is the peak of the whole 256-channel value.
module w14_first_value_client (
    input  logic clk, reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic store_frame,
    input  logic [3:0] head_index,
    input  logic [12:0] vector_base,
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
    input  logic [31:0] mem_resp_data
);
    typedef enum logic [3:0] {IDLE, SCAN, SCAN_ACK, START_FRAME, STORE_WAIT, INPUT_READ,
                              INPUT_ACK, INPUT_SEND, LOAD, LOAD_WRITE, LOAD_ACK, FAILED, DONE} phase_t;
    phase_t phase;
    logic saving, published, frame_ready, frame_done, frame_error, frame_saturated;
    logic frame_req, frame_write, frame_resp_ready, input_ready, result_valid, result_ready;
    logic [12:0] frame_address, base, write_address;
    logic [31:0] frame_data, peak, sample;
    logic [8:0] index, result_channel;
    logic [3:0] saved_head;
    logic signed [31:0] result, transported_result;
    wire frame_memory = phase == STORE_WAIT || phase == LOAD;
    wire bad_command = (!store_frame && !published) ||
                       ({1'b0, vector_base} + (store_frame ? 14'd256 : 14'd16) > 14'd7168);
    wire [31:0] magnitude = mem_resp_data[31] ? -mem_resp_data : mem_resp_data;

    assign start_ready = !reset && phase == IDLE;
    assign done_valid = !reset && phase == DONE;
    assign result_ready = (phase == LOAD && done_error) || (phase == LOAD_ACK && mem_resp_valid);
    assign mem_req_valid = !reset && (frame_memory ? frame_req :
                                      phase == SCAN || phase == INPUT_READ || phase == LOAD_WRITE);
    assign mem_req_address = frame_memory ? frame_address : phase == LOAD_WRITE ? write_address : base + 13'(index);
    assign mem_req_write = frame_memory ? frame_write : phase == LOAD_WRITE;
    assign mem_req_data = frame_memory ? frame_data : sample;
    assign mem_resp_ready = !reset && (frame_memory ? frame_resp_ready :
                                      phase == SCAN_ACK || phase == INPUT_ACK || phase == LOAD_ACK);
    w8_q16_transport transport (.value(result), .transported(transported_result));

    w8_first_value_sram #(.SRAM_BANKS(7), .FIRST_VALUE_BASE(5446), .STATE_HEADS(16)) value_memory (
        .clk, .reset(reset || phase == FAILED),
        .start_valid(phase == START_FRAME), .start_ready(frame_ready), .store_frame(saving), .peak_q16(peak),
        .read_head({1'b0, saved_head}), .input_valid(phase == INPUT_SEND), .input_ready, .input_q16(sample),
        .result_valid, .result_ready, .result_channel, .result_q16(result), .done_valid(frame_done),
        .done_ready(frame_memory), .done_error(frame_error), .done_saturated(frame_saturated),
        .mem_req_valid(frame_req), .mem_req_ready(frame_memory && mem_req_ready), .mem_addr(frame_address),
        .mem_write(frame_write), .mem_write_data(frame_data), .mem_resp_valid(frame_memory && mem_resp_valid),
        .mem_resp_ready(frame_resp_ready), .mem_resp_error, .mem_read_data(mem_resp_data)
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            done_error <= 0;
            published <= 0;
        end else begin
            case (phase)
                IDLE: if (start_valid) begin
                    base <= vector_base;
                    saved_head <= head_index;
                    saving <= store_frame;
                    peak <= 0;
                    index <= 0;
                    if (store_frame) published <= 0;
                    done_error <= bad_command;
                    phase <= bad_command ? DONE : store_frame ? SCAN : START_FRAME;
                end
                SCAN: if (mem_req_ready) phase <= SCAN_ACK;
                SCAN_ACK: if (mem_resp_valid) begin
                    if (mem_resp_error) begin
                        done_error <= 1;
                        phase <= DONE;
                    end else begin
                        if (magnitude > peak) peak <= magnitude;
                        index <= index == 255 ? 9'd0 : index + 1'b1;
                        phase <= index == 255 ? START_FRAME : SCAN;
                    end
                end
                START_FRAME: if (frame_ready) phase <= saving ? STORE_WAIT : LOAD;
                STORE_WAIT: if (frame_done) begin
                    done_error <= frame_error || frame_saturated;
                    published <= !frame_error && !frame_saturated;
                    phase <= DONE;
                end else if (input_ready && index < 256) phase <= INPUT_READ;
                INPUT_READ: if (mem_req_ready) phase <= INPUT_ACK;
                INPUT_ACK: if (mem_resp_valid) begin
                    sample <= mem_resp_data;
                    if (mem_resp_error) done_error <= 1;
                    phase <= mem_resp_error ? FAILED : INPUT_SEND;
                end
                INPUT_SEND: if (input_ready) begin
                    index <= index + 1'b1;
                    phase <= STORE_WAIT;
                end
                LOAD: if (frame_done) begin
                    done_error <= done_error || frame_error || frame_saturated;
                    phase <= DONE;
                end else if (result_valid && !done_error) begin
                    write_address <= base + 13'(result_channel[3:0]);
                    sample <= transported_result;
                    phase <= LOAD_WRITE;
                end
                LOAD_WRITE: if (mem_req_ready) phase <= LOAD_ACK;
                LOAD_ACK: if (mem_resp_valid) begin
                    done_error <= mem_resp_error;
                    phase <= LOAD;
                end
                FAILED: phase <= DONE;
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
