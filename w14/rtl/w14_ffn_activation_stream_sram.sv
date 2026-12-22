// Pack cached FFN keys with the exact Q16 square and streaming INT8 divider.
// The caller can prefetch key_index whenever key_wanted is asserted.
module w14_ffn_activation_stream_sram #(
    parameter int CHANNELS = 960,
    parameter bit STREAM_QUANTIZER = 1,
    localparam int INDEX_BITS = $clog2(CHANNELS),
    localparam int WORD_BITS = CHANNELS <= 4 ? 1 : $clog2(CHANNELS / 4)
) (
    input  logic clk, reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic [13:0] destination,
    input  logic signed [31:0] start_key_max_q16,
    input  logic key_valid, key_error,
    input  logic signed [31:0] key_q16,
    output logic key_ready, key_wanted,
    output logic [INDEX_BITS-1:0] key_index,
    output logic done_valid, done_error, done_saturated,
    input  logic done_ready,
    output logic [31:0] peak_q16,

    output logic mul_valid,
    input  logic mul_ready,
    output logic signed [31:0] mul_left, mul_right,
    input  logic product_valid,
    output logic product_ready,
    input  logic signed [67:0] product,

    output logic mem_req_valid,
    input  logic mem_req_ready,
    output logic [13:0] mem_addr,
    output logic [31:0] mem_data,
    input  logic mem_resp_valid, mem_resp_error,
    output logic mem_resp_ready
);
    typedef enum logic [3:0] {IDLE, START_PEAK, WAIT_PEAK, PULL, START_SQUARE, WAIT_SQUARE, FINISH, ABORT, DONE} phase_t;
    typedef enum logic [1:0] {COLLECT, WRITE_WORD, WAIT_ACK} word_phase_t;
    phase_t phase;
    word_phase_t word_phase;
    logic no_more_keys, peak_seen, math_live;
    logic [WORD_BITS-1:0] word_index;
    logic [1:0] byte_index;
    logic signed [31:0] square_input, square_result, transported;
    logic math_ready, math_valid, math_result_ready, math_saturated;
    logic quant_ready, code_valid, code_ready;
    logic signed [7:0] code;

    wire square_start = phase == START_PEAK || phase == START_SQUARE;
    wire key_take = key_valid && key_ready;
    wire last_key = key_index == INDEX_BITS'(CHANNELS - 1);
    wire zero_value = phase == PULL && key_valid && !key_error && key_q16 <= 0;
    wire squared_value = phase == WAIT_SQUARE && math_valid;
    wire [31:0] quant_value = squared_value ? $unsigned(transported) : '0;
    wire last_value = squared_value ? no_more_keys : last_key;
    wire invalid_value = (zero_value || squared_value) &&
                         (quant_value > peak_q16 || (last_value && !peak_seen && quant_value != peak_q16));
    wire write_ack = mem_resp_valid && mem_resp_ready;
    wire failure = (phase == PULL && key_valid && key_error) || invalid_value || (write_ack && mem_resp_error);
    wire quant_valid = (zero_value || squared_value) && !failure;
    wire last_word = word_index == WORD_BITS'(CHANNELS / 4 - 1);

    if (CHANNELS < 4 || CHANNELS > 2048 || CHANNELS % 4 != 0)
        initial $fatal(1, "Streaming activation needs complete SRAM words");

    assign start_ready = !reset && phase == IDLE;
    assign key_wanted = !reset && !no_more_keys &&
                        (phase == START_PEAK || phase == WAIT_PEAK || phase == PULL ||
                         phase == START_SQUARE || phase == WAIT_SQUARE);
    assign key_ready = !reset && phase == PULL && (key_error || key_q16 > 0 || invalid_value || quant_ready);
    assign done_valid = !reset && phase == DONE;
    assign mem_req_valid = !reset && word_phase == WRITE_WORD;
    assign mem_resp_ready = !reset && word_phase == WAIT_ACK;
    assign code_ready = !reset && word_phase == COLLECT && phase != ABORT;
    assign math_result_ready = phase == WAIT_PEAK || phase == ABORT ||
                               (phase == WAIT_SQUARE && (invalid_value || quant_ready));

    w8_q16_arithmetic square (
        .clk, .reset, .req_valid(square_start), .req_ready(math_ready), .operation(2'd2),
        .left(square_input), .right(square_input), .product_bias_q16(32'sd0),
        .mul_valid, .mul_ready, .mul_left, .mul_right, .product_valid, .product_ready, .product,
        .result_valid(math_valid), .result_ready(math_result_ready), .result(square_result), .saturated(math_saturated)
    );
    w8_q16_transport transport (.value(square_result), .transported);

    if (STREAM_QUANTIZER) begin : stream_divider
        w14_activation_quantize_stream quantizer (
            .clk, .reset(reset || phase == ABORT), .value_valid(quant_valid), .value_ready(quant_ready),
            .value_q16(quant_value), .peak_q16, .code_valid, .code_ready, .code_i8(code)
        );
    end else begin : serial_divider
        w8_activation_quantize quantizer (
            .clk, .reset(reset || phase == ABORT), .value_valid(quant_valid), .value_ready(quant_ready),
            .value_q16(quant_value), .peak_q16, .code_valid, .code_ready, .code_i8(code)
        );
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            word_phase <= COLLECT;
            math_live <= 0;
            no_more_keys <= 0;
            peak_seen <= 0;
            key_index <= 0;
            word_index <= 0;
            byte_index <= 0;
            square_input <= 0;
            peak_q16 <= 0;
            done_error <= 0;
            done_saturated <= 0;
            mem_addr <= 0;
            mem_data <= 0;
        end else begin
            if (square_start && math_ready) math_live <= 1;
            if (math_valid && math_result_ready) begin
                math_live <= 0;
                done_saturated <= done_saturated || math_saturated;
            end
            if (quant_valid && quant_ready && quant_value == peak_q16) peak_seen <= 1;

            case (word_phase)
                COLLECT: if (code_valid && code_ready && !failure) begin
                    mem_data <= {code, mem_data[31:8]};
                    byte_index <= byte_index + 1'b1;
                    if (&byte_index) word_phase <= WRITE_WORD;
                end
                WRITE_WORD: if (mem_req_ready) word_phase <= WAIT_ACK;
                WAIT_ACK: if (mem_resp_valid) begin
                    word_phase <= COLLECT;
                    if (!last_word) begin
                        word_index <= word_index + 1'b1;
                        mem_addr <= mem_addr + 1'b1;
                    end
                end
                default: word_phase <= COLLECT;
            endcase

            case (phase)
                IDLE: if (start_valid) begin
                    key_index <= 0;
                    word_index <= 0;
                    byte_index <= 0;
                    mem_addr <= destination;
                    no_more_keys <= 0;
                    peak_seen <= 0;
                    peak_q16 <= 0;
                    done_saturated <= 0;
                    done_error <= start_key_max_q16[31];
                    square_input <= start_key_max_q16;
                    if (start_key_max_q16[31]) phase <= DONE;
                    else phase <= start_key_max_q16 == 0 ? PULL : START_PEAK;
                end
                START_PEAK: if (math_ready) phase <= WAIT_PEAK;
                WAIT_PEAK: if (math_valid) begin
                    peak_q16 <= transported;
                    phase <= PULL;
                end
                PULL: if (key_take && !key_error) begin
                    if (last_key) no_more_keys <= 1;
                    else key_index <= key_index + 1'b1;
                    if (key_q16 > 0) begin
                        square_input <= key_q16;
                        phase <= START_SQUARE;
                    end else if (last_key) phase <= FINISH;
                end
                START_SQUARE: if (math_ready) phase <= WAIT_SQUARE;
                WAIT_SQUARE: if (math_valid && math_result_ready) phase <= no_more_keys ? FINISH : PULL;
                FINISH: if (write_ack && last_word) phase <= DONE;
                // Retire an accepted product and a published SRAM write
                // before exposing an error to the caller.
                ABORT: if (!math_live && word_phase == COLLECT) phase <= DONE;
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase

            if (failure) begin
                done_error <= 1;
                phase <= ABORT;
            end
        end
    end
endmodule
