// Filter streaming logits with the previous 130 generated tokens and the EOS rule.
// The caller supplies the class of each committed token from the tokenizer's ROM table.
module w8_story_policy #(
    parameter int SRAM_BASE = 0
) (
    input  logic clk,
    input  logic reset,
    input  logic commit_valid,
    output logic commit_ready,
    input  logic [11:0] commit_token,
    input  logic [1:0] commit_tail_class,
    input  logic prepare_valid,
    output logic prepare_ready,
    input  logic logit_valid,
    output logic logit_ready,
    input  logic [11:0] logit_token,
    input  logic signed [31:0] logit_q16,
    input  logic logit_last,
    output logic filtered_valid,
    input  logic filtered_ready,
    output logic [11:0] filtered_token,
    output logic signed [31:0] filtered_q16,
    output logic filtered_keep,
    output logic filtered_last,
    output logic error,
    output logic mem_req_valid,
    input  logic mem_req_ready,
    output logic [14:0] mem_addr,
    output logic mem_write,
    output logic [31:0] mem_write_data,
    output logic [31:0] mem_bit_enable,
    input  logic mem_resp_valid,
    output logic mem_resp_ready,
    input  logic mem_resp_error,
    input  logic [31:0] mem_read_data
);
    // 128 bitmap words followed by 130 token-history words.
    localparam logic [14:0] MASK_BASE = 15'(SRAM_BASE);
    localparam logic [14:0] HISTORY_BASE = MASK_BASE + 15'd128;
    typedef enum logic [4:0] {IDLE, COMMIT_WRITE, COMMIT_ACK, CLEAR_WRITE, CLEAR_ACK,
                              SCAN_READ, SCAN_GET, MARK_WRITE, MARK_ACK, FILTER_INPUT,
                              EOS_ADD_LOW, EOS_ADD_HIGH, EOS_CLIP,
                              MASK_READ, MASK_GET, SEND, FAILED} phase_t;
    phase_t phase;

    logic [7:0] history_count, history_next, scan_cursor, scan_left, story_step;
    logic [1:0] scan_seen, tail_class [3];
    logic [11:0] prev_a, prev_b, scan_a, scan_b, pending_token;
    logic [6:0] clear_word, mask_word;
    logic mask_loaded;
    logic [31:0] mask_data;
    logic sentence_end;
    logic signed [31:0] eos_bias;
    logic [16:0] eos_low, eos_high;

    // round(0.045 * 65536 * step) = 2949 * step + round(3 * step / 25).
    wire [7:0] extra_steps = story_step - 8'd54;
    wire [8:0] fractional_numerator = 9'(extra_steps) * 9'd3 + 9'd12;
    wire [8:0] fractional_bonus = fractional_numerator / 9'd25;
    wire [19:0] bonus_q16 = 20'd65536 + 20'(extra_steps) * 20'd2949 + 20'(fractional_bonus);
    wire [1:0] last_tail_class = tail_class[2] != 0 ? tail_class[2] :
                                tail_class[1] != 0 ? tail_class[1] : tail_class[0];
    wire [16:0] low_sum = {1'b0, filtered_q16[15:0]} + {1'b0, eos_bias[15:0]};
    wire [16:0] high_sum = {filtered_q16[31], filtered_q16[31:16]} + {eos_bias[31], eos_bias[31:16]} +
                           {16'b0, eos_low[16]};

    function automatic logic [7:0] next_history(input logic [7:0] slot);
        next_history = slot == 129 ? 8'd0 : slot + 1'b1;
    endfunction

    assign commit_ready = !reset && phase == IDLE;
    assign prepare_ready = !reset && phase == IDLE && !commit_valid;
    assign logit_ready = !reset && phase == FILTER_INPUT;
    assign filtered_valid = !reset && phase == SEND;
    assign filtered_keep = !mask_data[filtered_token[4:0]] && (filtered_token != 0 || sentence_end);
    assign error = phase == FAILED;

    always_comb begin
        mem_req_valid = 0;
        mem_resp_ready = 0;
        mem_addr = MASK_BASE;
        mem_write = 0;
        mem_write_data = 0;
        mem_bit_enable = '1;
        if (!reset) begin
            case (phase)
                COMMIT_WRITE: begin
                    mem_req_valid = 1;
                    mem_addr = HISTORY_BASE + 15'(history_next);
                    mem_write = 1;
                    mem_write_data = {20'b0, pending_token};
                end
                CLEAR_WRITE: begin
                    mem_req_valid = 1;
                    mem_addr = MASK_BASE + 15'(clear_word);
                    mem_write = 1;
                end
                SCAN_READ: begin
                    mem_req_valid = 1;
                    mem_addr = HISTORY_BASE + 15'(scan_cursor);
                end
                MARK_WRITE: begin
                    mem_req_valid = 1;
                    mem_addr = MASK_BASE + 15'(pending_token[11:5]);
                    mem_write = 1;
                    mem_write_data = '1;
                    mem_bit_enable = 32'd1 << pending_token[4:0];
                end
                MASK_READ: begin
                    mem_req_valid = 1;
                    mem_addr = MASK_BASE + 15'(filtered_token[11:5]);
                end
                COMMIT_ACK, CLEAR_ACK, SCAN_GET, MARK_ACK, MASK_GET: mem_resp_ready = 1;
                default: begin end
            endcase
        end
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            history_count <= 0;
            history_next <= 0;
            story_step <= 0;
            tail_class[0] <= 0;
            tail_class[1] <= 0;
            tail_class[2] <= 0;
            prev_a <= 0;
            prev_b <= 0;
            scan_cursor <= 0;
            scan_left <= 0;
            scan_seen <= 0;
            scan_a <= 0;
            scan_b <= 0;
            pending_token <= 0;
            clear_word <= 0;
            mask_word <= 0;
            mask_loaded <= 0;
            mask_data <= 0;
            sentence_end <= 0;
            eos_bias <= 0;
            eos_low <= 0;
            eos_high <= 0;
            filtered_token <= 0;
            filtered_q16 <= 0;
            filtered_last <= 0;
        end else if (mem_resp_valid && mem_resp_ready && mem_resp_error) begin
            phase <= FAILED;
        end else begin
            case (phase)
                IDLE: begin
                    if (commit_valid && commit_token != 0) begin
                        pending_token <= commit_token;
                        prev_a <= prev_b;
                        prev_b <= commit_token;
                        tail_class[0] <= tail_class[1];
                        tail_class[1] <= tail_class[2];
                        tail_class[2] <= commit_tail_class;
                        phase <= COMMIT_WRITE;
                    end else if (prepare_valid && prepare_ready) begin
                        sentence_end <= story_step >= 54 && last_tail_class == 1;
                        eos_bias <= story_step >= 166 ? 32'sd393216 : 32'({1'b0, bonus_q16});
                        clear_word <= 0;
                        mask_loaded <= 0;
                        scan_cursor <= history_count == 130 ? history_next : 0;
                        scan_left <= history_count;
                        scan_seen <= 0;
                        phase <= CLEAR_WRITE;
                    end
                end
                COMMIT_WRITE: if (mem_req_ready) phase <= COMMIT_ACK;
                COMMIT_ACK: if (mem_resp_valid) begin
                    history_next <= next_history(history_next);
                    if (history_count < 130) history_count <= history_count + 1'b1;
                    if (story_step != 255) story_step <= story_step + 1'b1;
                    phase <= IDLE;
                end
                CLEAR_WRITE: if (mem_req_ready) phase <= CLEAR_ACK;
                CLEAR_ACK: if (mem_resp_valid) begin
                    clear_word <= clear_word + 1'b1;
                    phase <= clear_word != 127 ? CLEAR_WRITE : scan_left >= 3 ? SCAN_READ : FILTER_INPUT;
                end
                SCAN_READ: if (mem_req_ready) phase <= SCAN_GET;
                SCAN_GET: if (mem_resp_valid) begin
                    scan_a <= scan_b;
                    scan_b <= mem_read_data[11:0];
                    scan_cursor <= next_history(scan_cursor);
                    scan_left <= scan_left - 1'b1;
                    if (scan_seen < 2) scan_seen <= scan_seen + 1'b1;
                    if (scan_seen == 2 && scan_a == prev_a && scan_b == prev_b) begin
                        pending_token <= mem_read_data[11:0];
                        phase <= MARK_WRITE;
                    end else begin
                        phase <= scan_left == 1 ? FILTER_INPUT : SCAN_READ;
                    end
                end
                MARK_WRITE: if (mem_req_ready) phase <= MARK_ACK;
                MARK_ACK: if (mem_resp_valid) phase <= scan_left == 0 ? FILTER_INPUT : SCAN_READ;
                FILTER_INPUT: if (logit_valid) begin
                    filtered_token <= logit_token;
                    filtered_last <= logit_last;
                    filtered_q16 <= logit_q16;
                    if (logit_token == 0 && sentence_end)
                        phase <= EOS_ADD_LOW;
                    else
                        phase <= mask_loaded && mask_word == logit_token[11:5] ? SEND : MASK_READ;
                end
                EOS_ADD_LOW: begin
                    eos_low <= low_sum;
                    phase <= EOS_ADD_HIGH;
                end
                EOS_ADD_HIGH: begin
                    eos_high <= high_sum;
                    phase <= EOS_CLIP;
                end
                EOS_CLIP: begin
                    if (eos_high[16] == eos_high[15]) filtered_q16 <= {eos_high[15:0], eos_low[15:0]};
                    else filtered_q16 <= eos_high[16] ? 32'sh80000000 : 32'sh7fffffff;
                    phase <= mask_loaded && mask_word == filtered_token[11:5] ? SEND : MASK_READ;
                end
                MASK_READ: if (mem_req_ready) phase <= MASK_GET;
                MASK_GET: if (mem_resp_valid) begin
                    mask_data <= mem_read_data;
                    mask_word <= filtered_token[11:5];
                    mask_loaded <= 1;
                    phase <= SEND;
                end
                SEND: if (filtered_ready) phase <= filtered_last ? IDLE : FILTER_INPUT;
                default: phase <= FAILED;
            endcase
        end
    end
endmodule
