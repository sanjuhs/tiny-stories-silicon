// Pack ReLU-squared FFN-key results into INT8 SRAM. A caller that caches
// every gain-applied key can supply its nonnegative maximum at admission.
module w8_ffn_activation_sram #(
    parameter int CHANNELS = 1536,
    parameter bit CACHED_KEY_MAX = 0,
    localparam int INDEX_BITS = $clog2(CHANNELS)
) (
    input  logic clk,
    input  logic reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic [13:0] destination,
    input  logic signed [31:0] start_key_max_q16,
    output logic replay_valid,
    input  logic replay_ready,
    input  logic key_valid,
    output logic key_ready,
    input  logic signed [31:0] key_q16,
    input  logic key_error,
    output logic [INDEX_BITS-1:0] key_index,
    output logic done_valid,
    input  logic done_ready,
    output logic done_error,
    output logic done_saturated,
    output logic [31:0] peak_q16,
    output logic mul_valid,
    input  logic mul_ready,
    output logic signed [31:0] mul_left,
    output logic signed [31:0] mul_right,
    input  logic product_valid,
    output logic product_ready,
    input  logic signed [67:0] product,
    output logic mem_req_valid,
    input  logic mem_req_ready,
    output logic [13:0] mem_addr,
    output logic [31:0] mem_data,
    input  logic mem_resp_valid,
    output logic mem_resp_ready,
    input  logic mem_resp_error
);
    typedef enum logic [3:0] {IDLE, INPUT_KEY, START_SQUARE, SQUARE, HANDLE_VALUE, REPLAY,
                              START_QUANTIZE, QUANTIZE, WRITE_PACKED, WAIT_WRITE, DONE} phase_t;
    phase_t phase;
    logic packing, peak_seen, preparing_peak;
    logic signed [31:0] input_value, squared, math_result;
    logic math_ready, math_valid, math_saturated;
    logic quant_ready, code_valid;
    logic signed [7:0] code;
    wire bad_destination = {1'b0, destination} + 15'(CHANNELS / 4) > 15'd16384;
    wire bad_start = bad_destination || (CACHED_KEY_MAX && start_key_max_q16[31]);
    wire square_peak = CACHED_KEY_MAX && start_key_max_q16 != 0;
    wire final_channel = key_index == INDEX_BITS'(CHANNELS - 1);
    wire last_byte = key_index[1:0] == 3;
    // The scored reference carries operator outputs through FP32 tensors.
    // Reproduce the loss of low Q16 bits for large nonnegative activations.
    logic signed [31:0] transported_square;
    w8_q16_transport transport (.value(math_result), .transported(transported_square));

    if (CHANNELS < 4 || CHANNELS > 2048 || CHANNELS % 4 != 0)
        initial $fatal(1, "FFN activation span needs at least one full SRAM word");

    assign start_ready = !reset && phase == IDLE;
    assign replay_valid = !reset && phase == REPLAY;
    assign key_ready = !reset && phase == INPUT_KEY;
    assign mem_req_valid = !reset && phase == WRITE_PACKED;
    assign mem_resp_ready = !reset && phase == WAIT_WRITE;
    assign done_valid = !reset && phase == DONE;

    w8_q16_arithmetic square (
        .clk, .reset, .req_valid(phase == START_SQUARE), .req_ready(math_ready), .operation(2'd2),
        .left(input_value), .right(input_value), .product_bias_q16(32'sd0),
        .mul_valid, .mul_ready, .mul_left, .mul_right, .product_valid, .product_ready, .product,
        .result_valid(math_valid), .result_ready(phase == SQUARE), .result(math_result), .saturated(math_saturated)
    );

    w8_activation_quantize quantizer (
        .clk, .reset, .value_valid(phase == START_QUANTIZE), .value_ready(quant_ready),
        .value_q16(squared), .peak_q16, .code_valid, .code_ready(phase == QUANTIZE), .code_i8(code)
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            packing <= 0;
            peak_seen <= 0;
            preparing_peak <= 0;
            key_index <= 0;
            input_value <= 0;
            squared <= 0;
            mem_addr <= 0;
            mem_data <= 0;
            peak_q16 <= 0;
            done_error <= 0;
            done_saturated <= 0;
        end else begin
            case (phase)
                IDLE: if (start_valid) begin
                    packing <= CACHED_KEY_MAX;
                    peak_seen <= 0;
                    preparing_peak <= square_peak && !bad_start;
                    key_index <= 0;
                    input_value <= CACHED_KEY_MAX ? start_key_max_q16 : 0;
                    peak_q16 <= 0;
                    mem_addr <= destination;
                    done_error <= bad_start;
                    done_saturated <= 0;
                    if (bad_start) phase <= DONE;
                    else phase <= square_peak ? START_SQUARE : INPUT_KEY;
                end
                INPUT_KEY: if (key_valid) begin
                    input_value <= key_q16;
                    squared <= 0;
                    done_error <= key_error;
                    phase <= key_error ? DONE : key_q16 <= 0 ? HANDLE_VALUE : START_SQUARE;
                end
                START_SQUARE: if (math_ready) phase <= SQUARE;
                SQUARE: if (math_valid) begin
                    squared <= transported_square;
                    done_saturated <= done_saturated || math_saturated;
                    phase <= HANDLE_VALUE;
                end
                HANDLE_VALUE: begin
                    if (CACHED_KEY_MAX && preparing_peak) begin
                        peak_q16 <= squared;
                        preparing_peak <= 0;
                        phase <= INPUT_KEY;
                    end else if (packing) begin
                        if ($unsigned(squared) == peak_q16) peak_seen <= 1;
                        done_error <= $unsigned(squared) > peak_q16 ||
                                      (final_channel && !peak_seen && $unsigned(squared) != peak_q16);
                        if ($unsigned(squared) > peak_q16 ||
                            (final_channel && !peak_seen && $unsigned(squared) != peak_q16)) phase <= DONE;
                        else phase <= START_QUANTIZE;
                    end else begin
                        if ($unsigned(squared) > peak_q16) peak_q16 <= squared;
                        if (final_channel) phase <= REPLAY;
                        else begin key_index <= key_index + 1'b1; phase <= INPUT_KEY; end
                    end
                end
                REPLAY: if (replay_ready) begin
                    packing <= 1;
                    key_index <= 0;
                    phase <= INPUT_KEY;
                end
                START_QUANTIZE: if (quant_ready) phase <= QUANTIZE;
                QUANTIZE: if (code_valid) begin
                    mem_data <= {code, mem_data[31:8]};
                    if (last_byte) phase <= WRITE_PACKED;
                    else begin key_index <= key_index + 1'b1; phase <= INPUT_KEY; end
                end
                WRITE_PACKED: if (mem_req_ready) phase <= WAIT_WRITE;
                WAIT_WRITE: if (mem_resp_valid) begin
                    done_error <= mem_resp_error;
                    mem_addr <= mem_addr + 1'b1;
                    key_index <= key_index + 1'b1;
                    phase <= final_channel || mem_resp_error ? DONE : INPUT_KEY;
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
