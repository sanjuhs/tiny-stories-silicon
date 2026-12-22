// Caravel story output and optional inference sequencing. Logits arrive in vocabulary order.
module tinystories_caravel_story_replay #(
    parameter bit STORY_POLICY = 0,
    parameter bit SEQUENCE_INFERENCE = 0,
    parameter bit DRAIN_HOST_CANCEL = 0,
    parameter logic [9:0] Q5_PASS_MASK = 10'h155,
    parameter int POLICY_SRAM_BASE = 14078,
    parameter logic [17:0] SAMPLER_BASE = 18'd236716,
    parameter logic [17:0] TOKEN_CLASS_BASE = 18'd237740,
    parameter logic [20:0] LENGTHS_BASE = 21'd203272,
    parameter logic [20:0] OFFSETS_BASE = 21'd205320,
    parameter logic [20:0] TEXT_BASE = 21'd205834,
    parameter int INFERENCE_PASSES = 10,
    parameter int INFERENCE_STATE_HEADS = 24,
    parameter int INFERENCE_STATE_LIMIT_WORDS = 14010,
    parameter int INFERENCE_SRAM_BANKS = 16,
    parameter int MAX_STORY_TOKENS = 200,
    localparam int INFERENCE_ADDR_BITS = 10 + $clog2(INFERENCE_SRAM_BANKS)
) (
    input  logic wb_clk_i,
    input  logic wb_rst_i,
    input  logic wbs_cyc_i,
    input  logic wbs_stb_i,
    input  logic wbs_we_i,
    input  logic [3:0] wbs_sel_i,
    input  logic [31:0] wbs_adr_i,
    input  logic [31:0] wbs_dat_i,
    output logic wbs_ack_o,
    output logic [31:0] wbs_dat_o,
    input  logic logit_valid,
    output logic logit_ready,
    input  logic [11:0] logit_token,
    input  logic signed [31:0] logit_q16,
    input  logic logit_keep,
    input  logic logit_last,
    // Also cancels the command producer after an internal story fault is drained.
    output logic rom_reset,
    output logic rom_req_valid,
    input  logic rom_req_ready,
    output logic [17:0] rom_address,
    input  logic rom_byte_valid,
    output logic rom_byte_ready,
    input  logic [7:0] rom_byte,
    input  logic rom_byte_error,
    output logic policy_mem_valid,
    input  logic policy_mem_ready,
    output logic [14:0] policy_mem_addr,
    output logic policy_mem_write,
    output logic [31:0] policy_mem_data,
    output logic [31:0] policy_mem_enable,
    input  logic policy_mem_resp_valid,
    output logic policy_mem_resp_ready,
    input  logic policy_mem_resp_error,
    input  logic [31:0] policy_mem_read_data,
    output logic generation_error,
    output logic story_busy,
    output logic arithmetic_command_valid,
    input  logic arithmetic_command_ready,
    output logic [1:0] arithmetic_command_operation,
    output logic [3:0] arithmetic_command_pass,
    output logic [11:0] arithmetic_command_token,
    output logic [14:0] arithmetic_command_state_base,
    output logic arithmetic_command_q5,
    input  logic arithmetic_done_valid,
    output logic arithmetic_done_ready,
    input  logic arithmetic_done_error
);
    typedef enum logic [2:0] {IDLE, FIRST_FRAME, NEXT_FRAME, STREAM, SAMPLE, RENDER,
                              CLASS_REQUEST, CLASS_RESPONSE} phase_t;
    phase_t phase;
    logic engine_start, engine_stop, engine_reset, engine_done;
    logic [31:0] engine_seed;
    logic [11:0] engine_prompt_tokens, prompt_id;
    logic prompt_valid, prompt_ready;
    logic sampler_start_ready, sampler_logit_ready, sample_valid, sample_ready, sample_empty;
    logic candidate_valid, candidate_keep, candidate_last;
    logic [11:0] candidate_token;
    logic signed [31:0] candidate_q16;
    logic sampler_lut_req, sampler_lut_ready, sampler_lut_resp, sampler_lut_accept;
    logic [8:0] sampler_lut_address;
    logic [11:0] sampled_id;
    logic terminal_sample;
    logic lut_word_valid, word_rom_request, word_rom_accept, word_error, word_upper;
    logic [17:0] word_read_address;
    logic [31:0] lut_word;
    logic renderer_token_ready, token_done, text_read, text_read_ready;
    logic [20:0] text_address;
    logic out_valid, out_ready, renderer_out_valid;
    logic [7:0] out_byte;
    logic policy_start_ready, policy_commit_ready, policy_error, policy_logit_ready;
    logic [11:0] policy_token;
    logic history_mem_valid, history_mem_write, history_mem_resp_ready;
    logic [14:0] history_mem_addr;
    logic [31:0] history_mem_data, history_mem_enable;
    logic sequence_busy, sequence_done, sequence_error, sequence_sample_ready;
    logic aborting, abort_fault, rom_held, rom_pending, policy_held, policy_pending;
    logic command_held, command_pending;
    logic logit_requested;
    logic clear_busy, clear_write, clear_resp_ready;
    logic [INFERENCE_ADDR_BITS-1:0] clear_addr;
    wire starting_frame = !aborting && (phase == FIRST_FRAME || phase == NEXT_FRAME) &&
                          (!SEQUENCE_INFERENCE || logit_requested);
    wire class_access = phase == CLASS_REQUEST || phase == CLASS_RESPONSE;
    wire lut_access = phase != IDLE && phase != RENDER && !class_access;
    wire host_reset = DRAIN_HOST_CANCEL ? wb_rst_i : engine_reset || engine_stop;
    wire host_cancel = DRAIN_HOST_CANCEL && (engine_stop || (engine_reset && !wb_rst_i));
    wire abort_complete = aborting && !(rom_held || rom_pending || policy_held || policy_pending ||
                                       (DRAIN_HOST_CANCEL && (command_held || command_pending)));
    wire text_address_error = phase == RENDER && text_read && |text_address[20:18];
    wire external_rom_error = (phase == RENDER || phase == CLASS_RESPONSE) &&
                              rom_byte_valid && rom_byte_ready && rom_byte_error;
    wire sampler_rom_error = lut_word_valid && sampler_lut_accept && word_error;
    wire story_fault = (sequence_done && sequence_error) ||
                       (phase != IDLE && (policy_error || text_address_error ||
                                         external_rom_error || sampler_rom_error));
    wire sequence_done_ready = !aborting && (!STORY_POLICY || policy_commit_ready || sequence_error);

    if (int'(SAMPLER_BASE) + 1024 > 262144 ||
        (STORY_POLICY && int'(TOKEN_CLASS_BASE) + 1024 > 262144) ||
        int'(LENGTHS_BASE) + 2048 > 262144 || int'(OFFSETS_BASE) + 512 > 262144 ||
        int'(TEXT_BASE) >= 262144)
        initial $fatal(1, "Story ROM table lies outside the byte interface");

    assign rom_reset = host_reset || abort_complete;
    assign story_busy = phase != IDLE || sequence_busy || sequence_done || engine_start || engine_done ||
                        (DRAIN_HOST_CANCEL && (aborting || host_cancel));
    assign logit_ready = DRAIN_HOST_CANCEL && aborting ? command_pending :
                         !aborting && phase == STREAM && (STORY_POLICY ? policy_logit_ready : sampler_logit_ready);
    assign sampler_lut_resp = !aborting && lut_word_valid;
    assign terminal_sample = sample_empty || sampled_id == 0;
    assign sample_ready = !aborting && phase == SAMPLE &&
                          (terminal_sample || renderer_token_ready) && sequence_sample_ready;

    assign rom_req_valid = !rom_reset && (!aborting || rom_held) &&
                           (phase == RENDER ? text_read && !text_address_error :
                            class_access ? phase == CLASS_REQUEST : lut_access && word_rom_request);
    assign rom_address = phase == RENDER ? text_address[17:0] : class_access ?
                         TOKEN_CLASS_BASE + {8'b0, policy_token[11:2]} : word_read_address;
    assign rom_byte_ready = !rom_reset && (aborting ? rom_pending :
                            phase == RENDER ? text_read_ready : class_access ?
                            phase == CLASS_RESPONSE && (rom_byte_error || policy_commit_ready) :
                            lut_access && word_rom_accept);
    assign policy_mem_valid = !rom_reset && (!aborting || policy_held) &&
                              (clear_busy ? clear_write : history_mem_valid);
    assign policy_mem_addr = clear_busy ? 15'(clear_addr) : history_mem_addr;
    assign policy_mem_write = clear_busy || history_mem_write;
    assign policy_mem_data = clear_busy ? 32'd0 : history_mem_data;
    assign policy_mem_enable = clear_busy ? 32'hffffffff : history_mem_enable;
    assign policy_mem_resp_ready = !rom_reset && (aborting ? policy_pending :
                                   clear_busy ? clear_resp_ready : history_mem_resp_ready);
    assign out_valid = !rom_reset && !aborting && !host_cancel && renderer_out_valid;

    // Each port permits one response outstanding. Keep an already offered request
    // stable while the arbiter holds it, then drain its response before resetting.
    always_ff @(posedge wb_clk_i) begin
        if (rom_reset) begin
            rom_held <= 0;
            rom_pending <= 0;
            policy_held <= 0;
            policy_pending <= 0;
            command_held <= 0;
            command_pending <= 0;
        end else begin
            rom_held <= rom_req_valid && !rom_req_ready;
            policy_held <= policy_mem_valid && !policy_mem_ready;
            if (rom_req_valid && rom_req_ready) rom_pending <= 1;
            else if (rom_byte_valid && rom_byte_ready) rom_pending <= 0;
            if (policy_mem_valid && policy_mem_ready) policy_pending <= 1;
            else if (policy_mem_resp_valid && policy_mem_resp_ready) policy_pending <= 0;
            command_held <= DRAIN_HOST_CANCEL && arithmetic_command_valid && !arithmetic_command_ready;
            if (DRAIN_HOST_CANCEL && arithmetic_command_valid && arithmetic_command_ready) command_pending <= 1;
            else if (arithmetic_done_valid && arithmetic_done_ready) command_pending <= 0;
        end
    end

    always_ff @(posedge wb_clk_i) begin
        if (host_reset) begin
            phase <= IDLE;
            aborting <= 0;
            abort_fault <= 0;
            engine_done <= 0;
            word_upper <= 0;
            policy_token <= 0;
            generation_error <= 0;
        end else begin
            engine_done <= 0;
            if (sampler_lut_req && sampler_lut_ready) word_upper <= sampler_lut_address[0];
            if (abort_complete) begin
                aborting <= 0;
                generation_error <= abort_fault && !host_cancel;
                engine_done <= abort_fault && !host_cancel;
                phase <= IDLE;
            end else if (aborting || story_fault || host_cancel) begin
                if (!aborting) abort_fault <= story_fault && !host_cancel;
                else if (host_cancel) abort_fault <= 0;
                aborting <= 1;
            end else if (sequence_done && sequence_done_ready) begin
                engine_done <= 1;
                phase <= IDLE;
            end else begin
                case (phase)
                    IDLE: if (engine_start) begin
                        generation_error <= 0;
                        phase <= FIRST_FRAME;
                    end
                    FIRST_FRAME, NEXT_FRAME: if (starting_frame && sampler_start_ready && policy_start_ready)
                        phase <= STREAM;
                    STREAM: if (candidate_valid && sampler_logit_ready && candidate_last) phase <= SAMPLE;
                    SAMPLE: if (sample_valid && sample_ready) begin
                        if (terminal_sample) begin
                            phase <= IDLE;
                            engine_done <= !SEQUENCE_INFERENCE;
                        end else begin
                            policy_token <= sampled_id;
                            phase <= RENDER;
                        end
                    end
                    RENDER: if (token_done) phase <= STORY_POLICY ? CLASS_REQUEST : NEXT_FRAME;
                    CLASS_REQUEST: if (rom_req_valid && rom_req_ready) phase <= CLASS_RESPONSE;
                    CLASS_RESPONSE: if (rom_byte_valid && rom_byte_ready) phase <= NEXT_FRAME;
                    default: phase <= IDLE;
                endcase
            end
        end
    end

    if (SEQUENCE_INFERENCE) begin : sequenced
        localparam int PASS_BITS = INFERENCE_PASSES > 1 ? $clog2(INFERENCE_PASSES) : 1;
        logic clear_start, clear_start_ready, clear_done, clear_done_ready, clear_error;
        logic [14:0] clear_words;
        logic [PASS_BITS-1:0] sequence_pass;
        logic sequence_command_valid, sequence_command_done_ready;
        wire generated_ready = !aborting && (STORY_POLICY
            ? phase == CLASS_RESPONSE && rom_byte_valid && rom_byte_ready && !rom_byte_error
            : phase == RENDER && token_done);
        wire cancel_sequence = !DRAIN_HOST_CANCEL && (engine_stop || aborting);

        if (INFERENCE_PASSES < 1 || INFERENCE_PASSES > 10 || INFERENCE_SRAM_BANKS < 1 ||
            INFERENCE_SRAM_BANKS > 16 || INFERENCE_STATE_LIMIT_WORDS > INFERENCE_SRAM_BANKS * 1024 ||
            (STORY_POLICY && (POLICY_SRAM_BASE < INFERENCE_STATE_LIMIT_WORDS ||
                              POLICY_SRAM_BASE + 258 > INFERENCE_SRAM_BANKS * 1024)))
            initial $fatal(1, "Invalid story sequencing or SRAM allocation");

        assign arithmetic_command_pass = 4'(sequence_pass);
        assign arithmetic_command_valid = sequence_command_valid &&
            (!DRAIN_HOST_CANCEL || !aborting || command_held);
        assign arithmetic_done_ready = DRAIN_HOST_CANCEL && aborting ? command_pending : sequence_command_done_ready;

        always_ff @(posedge wb_clk_i) begin
            if (rom_reset || cancel_sequence)
                logit_requested <= 0;
            else if (starting_frame && sampler_start_ready && policy_start_ready)
                logit_requested <= 0;
            else if (arithmetic_command_valid && arithmetic_command_ready && arithmetic_command_operation == 2)
                logit_requested <= 1;
        end

        w8_token_sequence #(.PASSES(INFERENCE_PASSES), .STATE_HEADS(INFERENCE_STATE_HEADS),
                            .STATE_LIMIT_WORDS(INFERENCE_STATE_LIMIT_WORDS), .MAX_STORY_TOKENS(MAX_STORY_TOKENS)) sequence_control (
            .clk(wb_clk_i), .reset(DRAIN_HOST_CANCEL ? rom_reset : engine_reset),
            .cancel_story(cancel_sequence), .start_valid(engine_start),
            .start_ready(), .q5_pass_mask(Q5_PASS_MASK[INFERENCE_PASSES-1:0]), .prompt_tokens(engine_prompt_tokens),
            .prompt_valid, .prompt_ready, .prompt_token(prompt_id),
            .clear_valid(clear_start), .clear_ready(clear_start_ready), .clear_words,
            .clear_done_valid(clear_done), .clear_done_ready, .clear_error,
            .command_valid(sequence_command_valid), .command_ready(arithmetic_command_ready && arithmetic_command_valid),
            .command_operation(arithmetic_command_operation), .command_pass(sequence_pass),
            .command_token(arithmetic_command_token), .command_state_base(arithmetic_command_state_base),
            .command_q5(arithmetic_command_q5), .command_done_valid(arithmetic_done_valid && !aborting),
            .command_done_ready(sequence_command_done_ready), .command_error(arithmetic_done_error),
            .sample_valid(!aborting && phase == SAMPLE && sample_valid && (terminal_sample || renderer_token_ready)),
            .sample_ready(sequence_sample_ready), .sample_token(terminal_sample ? 12'd0 : sampled_id),
            .generated_valid(), .generated_ready, .generated_token(),
            .busy(sequence_busy), .done_valid(sequence_done), .done_ready(sequence_done_ready), .done_error(sequence_error),
            .done_at_limit()
        );

        w8_clear_recurrent_state #(.SRAM_BANKS(INFERENCE_SRAM_BANKS), .RUNTIME_WORDS(1)) clear (
            .clk(wb_clk_i), .reset(rom_reset), .start_valid(clear_start),
            .start_ready(clear_start_ready), .start_words(clear_words[INFERENCE_ADDR_BITS:0]), .busy(clear_busy),
            .done_valid(clear_done), .done_ready(clear_done_ready), .done_error(clear_error),
            .write_valid(clear_write), .write_ready(clear_busy && policy_mem_valid && policy_mem_ready), .write_address(clear_addr),
            .resp_valid(clear_busy && policy_mem_resp_valid), .resp_ready(clear_resp_ready),
            .resp_error(policy_mem_resp_error)
        );
    end else begin : replay_only
        assign sequence_busy = 0;
        assign sequence_done = 0;
        assign sequence_error = 0;
        assign sequence_sample_ready = 1;
        assign prompt_ready = 0;
        assign logit_requested = 0;
        assign clear_busy = 0;
        assign clear_write = 0;
        assign clear_addr = 0;
        assign clear_resp_ready = 0;
        assign arithmetic_command_valid = 0;
        assign arithmetic_command_operation = 0;
        assign arithmetic_command_pass = 0;
        assign arithmetic_command_token = 0;
        assign arithmetic_command_state_base = 0;
        assign arithmetic_command_q5 = 0;
        assign arithmetic_done_ready = 0;
    end

    if (STORY_POLICY) begin : with_policy
        w8_story_policy #(.SRAM_BASE(POLICY_SRAM_BASE)) history (
            .clk(wb_clk_i), .reset(rom_reset || (phase == IDLE && engine_start)),
            .commit_valid(!aborting && phase == CLASS_RESPONSE && rom_byte_valid && !rom_byte_error),
            .commit_ready(policy_commit_ready), .commit_token(policy_token),
            .commit_tail_class(rom_byte[2*policy_token[1:0] +: 2]),
            .prepare_valid(starting_frame && sampler_start_ready), .prepare_ready(policy_start_ready),
            .logit_valid(!aborting && phase == STREAM && logit_valid), .logit_ready(policy_logit_ready),
            .logit_token, .logit_q16, .logit_last, .filtered_valid(candidate_valid),
            .filtered_ready(sampler_logit_ready && phase == STREAM), .filtered_token(candidate_token),
            .filtered_q16(candidate_q16), .filtered_keep(candidate_keep), .filtered_last(candidate_last),
            .error(policy_error), .mem_req_valid(history_mem_valid),
            .mem_req_ready(policy_mem_valid && policy_mem_ready && !clear_busy),
            .mem_addr(history_mem_addr), .mem_write(history_mem_write), .mem_write_data(history_mem_data),
            .mem_bit_enable(history_mem_enable), .mem_resp_valid(policy_mem_resp_valid && !clear_busy),
            .mem_resp_ready(history_mem_resp_ready), .mem_resp_error(policy_mem_resp_error),
            .mem_read_data(policy_mem_read_data)
        );
    end else begin : with_supplied_mask
        assign candidate_valid = !aborting && logit_valid && phase == STREAM;
        assign candidate_token = logit_token;
        assign candidate_q16 = logit_q16;
        assign candidate_keep = logit_keep;
        assign candidate_last = logit_last;
        assign policy_start_ready = 1;
        assign policy_commit_ready = 0;
        assign policy_logit_ready = 0;
        assign policy_error = 0;
        assign history_mem_valid = 0;
        assign history_mem_addr = 0;
        assign history_mem_write = 0;
        assign history_mem_data = 0;
        assign history_mem_enable = 0;
        assign history_mem_resp_ready = 0;
    end

    tinystories_caravel_wb bus (
        .wb_clk_i, .wb_rst_i, .wbs_cyc_i, .wbs_stb_i, .wbs_we_i, .wbs_sel_i,
        .wbs_adr_i, .wbs_dat_i, .wbs_ack_o, .wbs_dat_o,
        .engine_start_o(engine_start), .engine_stop_o(engine_stop), .engine_reset_o(engine_reset),
        .engine_seed_o(engine_seed), .engine_prompt_tokens_o(engine_prompt_tokens),
        .engine_busy_i(story_busy), .engine_done_i(engine_done),
        .engine_error_i(generation_error),
        .prompt_valid_o(prompt_valid), .prompt_ready_i(prompt_ready), .prompt_id_o(prompt_id),
        .byte_valid_i(out_valid), .byte_ready_o(out_ready), .byte_data_i(out_byte)
    );

    w8_top8_sampler sampler (
        .clk(wb_clk_i), .reset(rom_reset), .seed_valid(phase == FIRST_FRAME && starting_frame),
        .seed_ready(), .seed(engine_seed),
        .start_valid(starting_frame && policy_start_ready), .start_ready(sampler_start_ready),
        .logit_valid(!aborting && candidate_valid), .logit_ready(sampler_logit_ready), .logit_token(candidate_token),
        .logit_q16(candidate_q16), .logit_keep(candidate_keep), .logit_last(candidate_last), .lut_request_valid(sampler_lut_req),
        .lut_request_ready(sampler_lut_ready), .lut_address(sampler_lut_address), .lut_response_valid(sampler_lut_resp),
        .lut_response_ready(sampler_lut_accept), .lut_weight(word_upper ? lut_word[31:16] : lut_word[15:0]),
        .sample_valid, .sample_ready, .sample_token(sampled_id), .sample_empty
    );

    w8_rom_word_reader words (
        .clk(wb_clk_i), .reset(rom_reset), .req_valid(sampler_lut_req), .req_ready(sampler_lut_ready),
        .table_base(SAMPLER_BASE), .word_index({2'b0, sampler_lut_address[8:1]}),
        .word_valid(lut_word_valid), .word_ready(sampler_lut_accept), .word_data(lut_word), .word_error,
        .rom_req_valid(word_rom_request), .rom_req_ready(rom_req_valid && rom_req_ready && lut_access), .rom_address(word_read_address),
        .rom_byte_valid(rom_byte_valid && lut_access), .rom_byte_ready(word_rom_accept), .rom_byte, .rom_byte_error
    );

    token_text renderer (
        .clk(wb_clk_i), .reset(rom_reset), .lengths_base(LENGTHS_BASE), .offsets_base(OFFSETS_BASE),
        .bytes_base(TEXT_BASE), .token_id(sampled_id),
        .token_valid(!aborting && phase == SAMPLE && sample_valid && !terminal_sample && sequence_sample_ready),
        .token_ready(renderer_token_ready), .token_done, .rom_req_valid(text_read),
        .rom_req_ready(rom_req_valid && rom_req_ready && phase == RENDER), .rom_addr(text_address),
        .rom_data_valid(rom_byte_valid && phase == RENDER), .rom_data_ready(text_read_ready), .rom_data(rom_byte),
        .text_valid(renderer_out_valid), .text_ready(!aborting && out_ready), .text_byte(out_byte), .text_last()
    );
endmodule
