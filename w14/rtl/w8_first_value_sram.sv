// Store one token's first-pass values as Q8 codes and a shared FP16 scale.
// The producer scans the value projection for the peak, then streams it again.
// Later passes load one head at a time from the published frame.
module w8_first_value_sram #(
    parameter int SRAM_BANKS = 16,
    parameter int FIRST_VALUE_BASE = 13930,
    parameter int STATE_HEADS = 24,
    localparam int ADDR_BITS = 10 + $clog2(SRAM_BANKS)
) (
    input  logic clk,
    input  logic reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic store_frame,
    input  logic [31:0] peak_q16,
    input  logic [4:0] read_head,
    input  logic input_valid,
    output logic input_ready,
    input  logic signed [31:0] input_q16,
    output logic result_valid,
    input  logic result_ready,
    output logic [8:0] result_channel,
    output logic signed [31:0] result_q16,
    output logic done_valid,
    input  logic done_ready,
    output logic done_error,
    output logic done_saturated,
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
    typedef enum logic [3:0] {
        IDLE, PACK_SCALE, STORE_SCALE_VALUE, PACK_CODE, COLLECT_CODE,
        WRITE_CODES, WAIT_WRITE, WRITE_SCALE, WAIT_SCALE_WRITE,
        READ_SCALE, WAIT_SCALE_READ, READ_CODES, WAIT_READ, DEQUANTIZE, EMIT, DONE
    } phase_t;
    phase_t phase;
    logic published;
    logic [31:0] frame_peak, packed_codes;
    logic [39:0] scale_q24, new_scale_q24;
    logic [15:0] scale_fp16, new_scale_fp16;
    logic [6:0] word_index;
    logic [1:0] byte_index;
    logic [47:0] product;
    logic negative;
    logic peak_ready, scale_valid, scale_error;
    logic code_ready, code_valid, code_error;
    logic signed [7:0] code;

    localparam int FRAME_WORDS = 4 * STATE_HEADS;
    wire head_in_range = {1'b0, read_head} < 6'(STATE_HEADS);

    wire [31:0] input_absolute = input_q16[31] ? ~input_q16 + 1'b1 : input_q16;
    wire [7:0] read_code = packed_codes[7:0];
    wire [7:0] magnitude = read_code[7] ? ~read_code + 1'b1 : read_code;
    wire [15:0] saved_scale = mem_read_data[15:0];
    wire scale_bad = saved_scale[14:10] == 31 || (saved_scale[15] && saved_scale[14:0] != 0);
    wire [7:0] remainder_bits = product[7:0];
    wire round_up = remainder_bits > 8'd128 || (remainder_bits == 8'd128 && product[8]);
    wire [40:0] rounded = {1'b0, product[47:8]} + {40'b0, round_up};
    wire [40:0] limit = negative ? 41'd2147483648 : 41'd2147483647;
    wire saturated = rounded > limit;

    if (STATE_HEADS < 1 || STATE_HEADS > 32 ||
        FIRST_VALUE_BASE < 0 || FIRST_VALUE_BASE + FRAME_WORDS + 1 > SRAM_BANKS * 1024)
        initial $fatal(1, "First value codes and scale exceed SRAM capacity");

    assign start_ready = !reset && phase == IDLE;
    assign input_ready = !reset && phase == PACK_CODE && code_ready;
    assign result_valid = !reset && phase == EMIT;
    assign result_q16 = saturated ? limit[31:0] : negative ? ~rounded[31:0] + 1'b1 : rounded[31:0];
    assign done_valid = !reset && phase == DONE;
    assign mem_req_valid = !reset && (phase == WRITE_CODES || phase == WRITE_SCALE ||
                                     phase == READ_SCALE || phase == READ_CODES);
    assign mem_resp_ready = !reset && (phase == WAIT_WRITE || phase == WAIT_SCALE_WRITE ||
                                      phase == WAIT_SCALE_READ || phase == WAIT_READ);
    assign mem_addr = phase == WRITE_SCALE || phase == READ_SCALE ? ADDR_BITS'(FIRST_VALUE_BASE + FRAME_WORDS) :
                      ADDR_BITS'(FIRST_VALUE_BASE) + ADDR_BITS'(word_index);
    assign mem_write = phase == WRITE_CODES || phase == WRITE_SCALE;
    assign mem_write_data = phase == WRITE_SCALE ? {16'b0, scale_fp16} : packed_codes;

    w8_state_scale_pack pack_scale (
        .clk, .reset, .peak_valid(phase == PACK_SCALE), .peak_ready, .peak_q16(frame_peak), .bits(4'd8),
        .scale_valid, .scale_ready(phase == STORE_SCALE_VALUE), .scale_fp16(new_scale_fp16),
        .scale_q24(new_scale_q24), .format_error(scale_error)
    );

    w8_state_code_quantize pack_code (
        .clk, .reset, .req_valid(phase == PACK_CODE && input_valid && input_absolute <= frame_peak),
        .req_ready(code_ready), .value_q16(input_q16), .scale_q24, .bits(4'd8), .resp_valid(code_valid),
        .resp_ready(phase == COLLECT_CODE), .code, .precision_error(code_error)
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            published <= 0;
            done_error <= 0;
            done_saturated <= 0;
            frame_peak <= 0;
            packed_codes <= 0;
            scale_q24 <= 0;
            scale_fp16 <= 0;
            word_index <= 0;
            byte_index <= 0;
            result_channel <= 0;
            product <= 0;
            negative <= 0;
        end else if (mem_resp_valid && mem_resp_ready && mem_resp_error) begin
            done_error <= 1;
            phase <= DONE;
        end else begin
            case (phase)
                IDLE: if (start_valid) begin
                    done_saturated <= 0;
                    byte_index <= 0;
                    if (store_frame) begin
                        published <= 0;
                        done_error <= 0;
                        word_index <= 0;
                        frame_peak <= peak_q16;
                        phase <= PACK_SCALE;
                    end else begin
                        word_index <= {read_head, 2'b00};
                        result_channel <= {read_head, 4'b0000};
                        done_error <= !published || !head_in_range;
                        phase <= published && head_in_range ? READ_SCALE : DONE;
                    end
                end
                PACK_SCALE: if (peak_ready) phase <= STORE_SCALE_VALUE;
                STORE_SCALE_VALUE: if (scale_valid) begin
                    scale_q24 <= new_scale_q24;
                    scale_fp16 <= new_scale_fp16;
                    done_error <= scale_error;
                    phase <= scale_error ? DONE : PACK_CODE;
                end
                PACK_CODE: if (input_valid && input_ready) begin
                    done_error <= input_absolute > frame_peak;
                    phase <= input_absolute > frame_peak ? DONE : COLLECT_CODE;
                end
                COLLECT_CODE: if (code_valid) begin
                    packed_codes <= {code, packed_codes[31:8]};
                    byte_index <= byte_index + 1'b1;
                    done_error <= code_error;
                    phase <= code_error ? DONE : byte_index == 3 ? WRITE_CODES : PACK_CODE;
                end
                WRITE_CODES: if (mem_req_ready) phase <= WAIT_WRITE;
                WAIT_WRITE: if (mem_resp_valid) begin
                    word_index <= word_index + 1'b1;
                    phase <= word_index == 7'(FRAME_WORDS - 1) ? WRITE_SCALE : PACK_CODE;
                end
                WRITE_SCALE: if (mem_req_ready) phase <= WAIT_SCALE_WRITE;
                WAIT_SCALE_WRITE: if (mem_resp_valid) begin
                    published <= 1;
                    phase <= DONE;
                end
                READ_SCALE: if (mem_req_ready) phase <= WAIT_SCALE_READ;
                WAIT_SCALE_READ: if (mem_resp_valid) begin
                    if (saved_scale[14:10] == 0) scale_q24 <= {30'b0, saved_scale[9:0]};
                    else scale_q24 <= {29'b0, 1'b1, saved_scale[9:0]} << (saved_scale[14:10] - 1'b1);
                    done_error <= scale_bad;
                    phase <= scale_bad ? DONE : READ_CODES;
                end
                READ_CODES: if (mem_req_ready) phase <= WAIT_READ;
                WAIT_READ: if (mem_resp_valid) begin
                    packed_codes <= mem_read_data;
                    phase <= DEQUANTIZE;
                end
                DEQUANTIZE: begin
                    product <= magnitude * scale_q24;
                    negative <= read_code[7];
                    packed_codes <= packed_codes >> 8;
                    phase <= EMIT;
                end
                EMIT: if (result_ready) begin
                    done_saturated <= done_saturated || saturated;
                    if (result_channel[3:0] == 15) begin
                        phase <= DONE;
                    end else begin
                        result_channel <= result_channel + 1'b1;
                        if (result_channel[1:0] == 3) begin
                            word_index <= word_index + 1'b1;
                            phase <= READ_CODES;
                        end else begin
                            phase <= DEQUANTIZE;
                        end
                    end
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
