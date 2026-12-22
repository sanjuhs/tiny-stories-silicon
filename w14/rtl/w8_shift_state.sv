// Emit previous-current for a head-aligned shift vector, with optional packed Q6 writeback.
module w8_shift_state #(
    parameter int SRAM_BANKS = 16,
    parameter int STATE_HEADS = 24,
    localparam int ADDR_BITS = 10 + $clog2(SRAM_BANKS)
) (
    input  logic clk,
    input  logic reset,
    input  logic abort,
    input  logic start_valid,
    output logic start_ready,
    input  logic [ADDR_BITS-1:0] pass_state_base,
    input  logic [ADDR_BITS-1:0] current_base,
    input  logic q5_matrix,
    input  logic ffn_shift,
    input  logic read_only,
    output logic result_valid,
    input  logic result_ready,
    output logic [8:0] result_index,
    output logic signed [31:0] result_current_q16,
    output logic signed [31:0] result_shift_q16,
    output logic done_valid,
    input  logic done_ready,
    output logic done_error,
    output logic done_saturated,
    output logic mem_req_valid,
    input  logic mem_req_ready,
    output logic [ADDR_BITS-1:0] mem_addr,
    output logic mem_write,
    output logic [31:0] mem_write_data,
    output logic [31:0] mem_bit_enable,
    input  logic mem_resp_valid,
    output logic mem_resp_ready,
    input  logic mem_resp_error,
    input  logic [31:0] mem_read_data
);
    typedef enum logic [4:0] {
        IDLE, READ_SCALE, GET_SCALE, SCAN, SCAN_RESPONSE, PACK_SCALE, WAIT_SCALE,
        REFILL_OLD, WAIT_OLD, READ_CURRENT, WAIT_CURRENT, DEQUANTIZE, EMIT,
        PACK_CODE, WAIT_CODE, WRITE_CODE, WRITE_ACK, WRITE_SCALE, SCALE_ACK, ABORT_RESPONSE, DONE
    } phase_t;
    phase_t phase;
    logic [ADDR_BITS-1:0] input_addr, codes_addr, scale_addr;
    logic high_half, scan_only;
    logic [6:0] words_read, words_written;
    logic [5:0] old_count, new_count;
    logic [37:0] old_bits, new_bits;
    logic [31:0] peak;
    logic [39:0] previous_scale, updated_scale, packed_scale;
    logic [15:0] updated_fp16, packed_fp16;
    logic [45:0] prev_product;
    logic previous_negative;
    logic peak_ready, scale_valid, scale_error;
    logic code_ready, code_valid, code_error;
    logic signed [7:0] code;
    logic request_held;
    wire abort_active = abort && phase != IDLE && phase != DONE;

    localparam int WIDTH = 16 * STATE_HEADS;
    localparam int SHIFT_WORDS = 3 * STATE_HEADS;
    // Include a maximum 32-head pass even when the address port is only 10 bits.
    localparam int SPAN_BITS = ADDR_BITS + 2;
    localparam logic [8:0] LAST_CHANNEL = 9'(WIDTH - 1);
    wire [SPAN_BITS-1:0] shift_start = SPAN_BITS'(pass_state_base) +
                                      SPAN_BITS'((q5_matrix ? 48 : 56) * STATE_HEADS);
    wire [SPAN_BITS-1:0] pass_end = shift_start + SPAN_BITS'(2 * SHIFT_WORDS + 1);
    wire [SPAN_BITS-1:0] input_end = SPAN_BITS'(current_base) + SPAN_BITS'(WIDTH);
    wire bad_span = pass_end > SPAN_BITS'(SRAM_BANKS * 1024) ||
                    input_end > SPAN_BITS'(SRAM_BANKS * 1024) ||
                    (SPAN_BITS'(current_base) < pass_end && SPAN_BITS'(pass_state_base) < input_end);
    wire [15:0] saved_fp16 = high_half ? mem_read_data[31:16] : mem_read_data[15:0];
    wire invalid_fp16 = saved_fp16[14:10] == 31 || (saved_fp16[15] && saved_fp16[14:0] != 0);
    wire [5:0] prev_code = old_bits[5:0];
    wire [5:0] magnitude = prev_code[5] ? ~prev_code + 1'b1 : prev_code;
    wire [7:0] fraction = prev_product[7:0];
    wire round_up = fraction > 8'd128 || (fraction == 8'd128 && prev_product[8]);
    wire [38:0] rounded = {1'b0, prev_product[45:8]} + {38'b0, round_up};
    wire [38:0] limit = previous_negative ? 39'd2147483648 : 39'd2147483647;
    wire previous_saturated = rounded > limit;
    wire [31:0] prior_q16 = previous_saturated ? limit[31:0] :
                             previous_negative ? ~rounded[31:0] + 1'b1 : rounded[31:0];
    wire signed [32:0] difference = $signed({prior_q16[31], prior_q16}) -
                                     $signed({result_current_q16[31], result_current_q16});
    wire difference_saturated = difference[32] != difference[31];
    wire [31:0] absolute = mem_read_data[31] ? ~mem_read_data + 1'b1 : mem_read_data;
    wire [37:0] appended_code = new_bits | ({32'b0, code[5:0]} << new_count);

    if (STATE_HEADS < 1 || STATE_HEADS > 32)
        initial $fatal(1, "Shift state must contain one to 32 heads of 16 channels");

    function automatic logic [39:0] fp16_to_q24(input logic [15:0] bits);
        if (bits[14:10] == 0)
            fp16_to_q24 = {30'b0, bits[9:0]};
        else
            fp16_to_q24 = {29'b0, 1'b1, bits[9:0]} << (bits[14:10] - 1'b1);
    endfunction

    assign start_ready = !reset && phase == IDLE;
    assign done_valid = !reset && phase == DONE;
    assign result_valid = !reset && !abort_active && phase == EMIT;
    assign result_shift_q16 = difference_saturated ? (difference[32] ? 32'h80000000 : 32'h7fffffff) :
                              difference[31:0];
    assign mem_req_valid = !reset && (!abort_active || request_held) &&
                           (phase == READ_SCALE || phase == SCAN || phase == REFILL_OLD ||
                           phase == READ_CURRENT || phase == WRITE_CODE || phase == WRITE_SCALE);
    assign mem_resp_ready = !reset && (phase == GET_SCALE || phase == SCAN_RESPONSE || phase == WAIT_OLD ||
                            phase == WAIT_CURRENT || phase == WRITE_ACK || phase == SCALE_ACK || phase == ABORT_RESPONSE);
    assign mem_write = phase == WRITE_CODE || phase == WRITE_SCALE;
    assign mem_write_data = phase == WRITE_SCALE ? {updated_fp16, updated_fp16} : new_bits[31:0];
    assign mem_bit_enable = phase == WRITE_SCALE ? (high_half ? 32'hffff0000 : 32'h0000ffff) : 32'hffffffff;

    always_comb begin
        case (phase)
            READ_SCALE, WRITE_SCALE: mem_addr = scale_addr;
            SCAN, READ_CURRENT: mem_addr = input_addr + ADDR_BITS'(result_index);
            REFILL_OLD: mem_addr = codes_addr + ADDR_BITS'(words_read);
            WRITE_CODE: mem_addr = codes_addr + ADDR_BITS'(words_written);
            default: mem_addr = 0;
        endcase
    end

    w8_state_scale_pack pack_scale (
        .clk, .reset(reset || abort_active), .peak_valid(phase == PACK_SCALE), .peak_ready, .peak_q16(peak), .bits(4'd6),
        .scale_valid, .scale_ready(phase == WAIT_SCALE), .scale_fp16(packed_fp16), .scale_q24(packed_scale),
        .format_error(scale_error)
    );

    w8_state_code_quantize pack_sample (
        .clk, .reset(reset || abort_active), .req_valid(phase == PACK_CODE), .req_ready(code_ready), .value_q16(result_current_q16),
        .scale_q24(updated_scale), .bits(4'd6), .resp_valid(code_valid), .resp_ready(phase == WAIT_CODE),
        .code, .precision_error(code_error)
    );

    always_ff @(posedge clk)
        if (reset) request_held <= 0;
        else request_held <= mem_req_valid && !mem_req_ready;

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            input_addr <= 0;
            codes_addr <= 0;
            scale_addr <= 0;
            high_half <= 0;
            scan_only <= 0;
            result_index <= 0;
            result_current_q16 <= 0;
            done_error <= 0;
            done_saturated <= 0;
            words_read <= 0;
            words_written <= 0;
            old_count <= 0;
            new_count <= 0;
            old_bits <= 0;
            new_bits <= 0;
            peak <= 0;
            previous_scale <= 0;
            updated_scale <= 0;
            updated_fp16 <= 0;
            prev_product <= 0;
            previous_negative <= 0;
        end else if (abort_active) begin
            done_error <= 1;
            if (mem_req_valid) begin
                if (mem_req_ready) phase <= ABORT_RESPONSE;
            end else if (!mem_resp_ready || mem_resp_valid) phase <= DONE;
        end else if (mem_resp_valid && mem_resp_ready && mem_resp_error) begin
            done_error <= 1;
            phase <= DONE;
        end else begin
            case (phase)
                IDLE: if (start_valid) begin
                    input_addr <= current_base;
                    codes_addr <= ADDR_BITS'(shift_start) + (ffn_shift ? ADDR_BITS'(SHIFT_WORDS) : '0);
                    scale_addr <= ADDR_BITS'(shift_start) + ADDR_BITS'(2 * SHIFT_WORDS);
                    high_half <= ffn_shift;
                    scan_only <= read_only;
                    result_index <= 0;
                    words_read <= 0;
                    words_written <= 0;
                    old_count <= 0;
                    new_count <= 0;
                    old_bits <= 0;
                    new_bits <= 0;
                    peak <= 0;
                    done_error <= bad_span;
                    done_saturated <= 0;
                    phase <= bad_span ? DONE : READ_SCALE;
                end
                READ_SCALE: if (mem_req_ready) phase <= GET_SCALE;
                GET_SCALE: if (mem_resp_valid) begin
                    previous_scale <= fp16_to_q24(saved_fp16);
                    done_error <= invalid_fp16;
                    if (invalid_fp16) phase <= DONE;
                    else phase <= scan_only ? REFILL_OLD : SCAN;
                end
                SCAN: if (mem_req_ready) phase <= SCAN_RESPONSE;
                SCAN_RESPONSE: if (mem_resp_valid) begin
                    if (absolute > peak) peak <= absolute;
                    result_index <= result_index == LAST_CHANNEL ? 9'd0 : result_index + 1'b1;
                    phase <= result_index == LAST_CHANNEL ? PACK_SCALE : SCAN;
                end
                PACK_SCALE: if (peak_ready) phase <= WAIT_SCALE;
                WAIT_SCALE: if (scale_valid) begin
                    updated_scale <= packed_scale;
                    updated_fp16 <= packed_fp16;
                    done_error <= scale_error;
                    phase <= scale_error ? DONE : REFILL_OLD;
                end
                REFILL_OLD: if (mem_req_ready) phase <= WAIT_OLD;
                WAIT_OLD: if (mem_resp_valid) begin
                    old_bits <= old_bits | ({6'b0, mem_read_data} << old_count);
                    old_count <= old_count + 6'd32;
                    words_read <= words_read + 1'b1;
                    phase <= READ_CURRENT;
                end
                READ_CURRENT: if (mem_req_ready) phase <= WAIT_CURRENT;
                WAIT_CURRENT: if (mem_resp_valid) begin
                    result_current_q16 <= mem_read_data;
                    phase <= DEQUANTIZE;
                end
                DEQUANTIZE: begin
                    prev_product <= magnitude * previous_scale;
                    previous_negative <= prev_code[5];
                    old_bits <= old_bits >> 6;
                    old_count <= old_count - 6'd6;
                    phase <= EMIT;
                end
                EMIT: if (result_ready) begin
                    done_saturated <= done_saturated || previous_saturated || difference_saturated;
                    if (!scan_only) begin
                        phase <= PACK_CODE;
                    end else if (result_index == LAST_CHANNEL) begin
                        phase <= DONE;
                    end else begin
                        result_index <= result_index + 1'b1;
                        phase <= old_count < 6 ? REFILL_OLD : READ_CURRENT;
                    end
                end
                PACK_CODE: if (code_ready) phase <= WAIT_CODE;
                WAIT_CODE: if (code_valid) begin
                    new_bits <= appended_code;
                    new_count <= new_count + 6'd6;
                    done_error <= code_error;
                    if (code_error) begin
                        phase <= DONE;
                    end else if (new_count >= 26) begin
                        phase <= WRITE_CODE;
                    end else begin
                        result_index <= result_index + 1'b1;
                        phase <= old_count < 6 ? REFILL_OLD : READ_CURRENT;
                    end
                end
                WRITE_CODE: if (mem_req_ready) phase <= WRITE_ACK;
                WRITE_ACK: if (mem_resp_valid) begin
                    new_bits <= new_bits >> 32;
                    new_count <= new_count - 6'd32;
                    words_written <= words_written + 1'b1;
                    if (result_index == LAST_CHANNEL) begin
                        phase <= WRITE_SCALE;
                    end else begin
                        result_index <= result_index + 1'b1;
                        phase <= old_count < 6 ? REFILL_OLD : READ_CURRENT;
                    end
                end
                WRITE_SCALE: if (mem_req_ready) phase <= SCALE_ACK;
                SCALE_ACK: if (mem_resp_valid) phase <= DONE;
                ABORT_RESPONSE: if (mem_resp_valid) phase <= DONE;
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
