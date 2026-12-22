// Sequence cold start, prompt tokens, recurrent passes, logits and sampled-token feedback.
module w8_token_sequence #(
    parameter int PASSES = 10,
    parameter int STATE_LIMIT_WORDS = 14010,
    parameter int MAX_STORY_TOKENS = 200,
    parameter int STATE_HEADS = 24,
    localparam int PASS_BITS = PASSES > 1 ? $clog2(PASSES) : 1,
    localparam int STORY_COUNT_BITS = $clog2(MAX_STORY_TOKENS + 1)
) (
    input  logic clk,
    input  logic reset,
    input  logic cancel_story,
    input  logic start_valid,
    output logic start_ready,
    input  logic [PASSES-1:0] q5_pass_mask,
    input  logic [11:0] prompt_tokens,
    input  logic prompt_valid,
    output logic prompt_ready,
    input  logic [11:0] prompt_token,
    output logic clear_valid,
    input  logic clear_ready,
    output logic [14:0] clear_words,
    input  logic clear_done_valid,
    output logic clear_done_ready,
    input  logic clear_error,
    output logic command_valid,
    input  logic command_ready,
    output logic [1:0] command_operation,
    output logic [PASS_BITS-1:0] command_pass,
    output logic [11:0] command_token,
    output logic [14:0] command_state_base,
    output logic command_q5,
    input  logic command_done_valid,
    output logic command_done_ready,
    input  logic command_error,
    input  logic sample_valid,
    output logic sample_ready,
    input  logic [11:0] sample_token,
    output logic generated_valid,
    input  logic generated_ready,
    output logic [11:0] generated_token,
    output logic busy,
    output logic done_valid,
    input  logic done_ready,
    output logic done_error,
    output logic done_at_limit
);
    localparam logic [1:0] EMBED = 0, RECURRENT_PASS = 1, LOGITS = 2;
    // Two Q6 shifts each consume three words per head. Their FP16 scales share a word.
    localparam int SHIFT_WORDS = 6 * STATE_HEADS + 1;
    localparam logic [14:0] Q5_WORDS = 15'(48 * STATE_HEADS + SHIFT_WORDS);
    localparam logic [14:0] Q6_WORDS = 15'(56 * STATE_HEADS + SHIFT_WORDS);
    typedef enum logic [3:0] {IDLE, STATE_PLAN, CLEAR, WAIT_CLEAR, ISSUE, WAIT_COMMAND, PROMPT,
                              SAMPLE, EMIT, DONE} phase_t;
    phase_t phase;
    logic [PASSES-1:0] precision;
    logic [PASS_BITS-1:0] plan_pass;
    logic [11:0] prompt_left;
    logic [STORY_COUNT_BITS-1:0] generated_count;
    wire enabled = !reset && !cancel_story;
    wire [14:0] next_plan = clear_words + (precision[plan_pass] ? Q5_WORDS : Q6_WORDS);
    wire last_pass = command_pass == PASS_BITS'(PASSES - 1);

    if (PASSES < 1 || PASSES > 16 || STATE_HEADS < 1 || STATE_HEADS > 32 || MAX_STORY_TOKENS < 1 ||
        STATE_LIMIT_WORDS < 0 || STATE_LIMIT_WORDS > 32767) begin : invalid_configuration
        initial $fatal(1, "Invalid recurrent pass, storage or sample limit configuration");
    end

    assign start_ready = enabled && phase == IDLE;
    assign busy = enabled && phase != IDLE && phase != DONE;
    assign clear_valid = enabled && phase == CLEAR;
    assign clear_done_ready = enabled && phase == WAIT_CLEAR;
    assign command_valid = enabled && phase == ISSUE;
    assign command_done_ready = enabled && phase == WAIT_COMMAND;
    assign prompt_ready = enabled && phase == PROMPT;
    assign sample_ready = enabled && phase == SAMPLE;
    assign generated_valid = enabled && phase == EMIT;
    assign generated_token = command_token;
    assign done_valid = enabled && phase == DONE;
    assign command_q5 = precision[command_pass];

    always_ff @(posedge clk) begin
        if (!enabled) begin
            phase <= IDLE;
            precision <= 0;
            plan_pass <= 0;
            prompt_left <= 0;
            generated_count <= 0;
            clear_words <= 0;
            command_operation <= EMBED;
            command_pass <= 0;
            command_token <= 0;
            command_state_base <= 0;
            done_error <= 0;
            done_at_limit <= 0;
        end else begin
            case (phase)
                IDLE: if (start_valid) begin
                    precision <= q5_pass_mask;
                    plan_pass <= 0;
                    prompt_left <= prompt_tokens;
                    generated_count <= 0;
                    clear_words <= 0;
                    command_operation <= EMBED;
                    command_token <= 0;
                    done_error <= 0;
                    done_at_limit <= 0;
                    phase <= STATE_PLAN;
                end
                STATE_PLAN: begin
                    clear_words <= next_plan;
                    if (plan_pass == PASS_BITS'(PASSES - 1)) begin
                        done_error <= next_plan > 15'(STATE_LIMIT_WORDS);
                        phase <= next_plan > 15'(STATE_LIMIT_WORDS) ? DONE : CLEAR;
                    end else begin
                        plan_pass <= plan_pass + 1'b1;
                    end
                end
                CLEAR: if (clear_ready) phase <= WAIT_CLEAR;
                WAIT_CLEAR: if (clear_done_valid) begin
                    done_error <= clear_error;
                    phase <= clear_error ? DONE : ISSUE;
                end
                ISSUE: if (command_ready) phase <= WAIT_COMMAND;
                WAIT_COMMAND: if (command_done_valid) begin
                    if (command_error) begin
                        done_error <= 1;
                        phase <= DONE;
                    end else begin
                        case (command_operation)
                            EMBED: begin
                                command_operation <= RECURRENT_PASS;
                                command_pass <= 0;
                                command_state_base <= 0;
                                phase <= ISSUE;
                            end
                            RECURRENT_PASS: begin
                                if (!last_pass) begin
                                    command_pass <= command_pass + 1'b1;
                                    command_state_base <= command_state_base + (command_q5 ? Q5_WORDS : Q6_WORDS);
                                    phase <= ISSUE;
                                end else if (prompt_left != 0) begin
                                    phase <= PROMPT;
                                end else begin
                                    command_operation <= LOGITS;
                                    phase <= ISSUE;
                                end
                            end
                            LOGITS: phase <= SAMPLE;
                            default: begin
                                done_error <= 1;
                                phase <= DONE;
                            end
                        endcase
                    end
                end
                PROMPT: if (prompt_valid) begin
                    prompt_left <= prompt_left - 1'b1;
                    command_operation <= EMBED;
                    command_token <= prompt_token;
                    phase <= ISSUE;
                end
                SAMPLE: if (sample_valid) begin
                    if (sample_token == 0) begin
                        phase <= DONE;
                    end else begin
                        command_token <= sample_token;
                        generated_count <= generated_count + 1'b1;
                        phase <= EMIT;
                    end
                end
                EMIT: if (generated_ready) begin
                    if (generated_count == STORY_COUNT_BITS'(MAX_STORY_TOKENS)) begin
                        done_at_limit <= 1;
                        phase <= DONE;
                    end else begin
                        command_operation <= EMBED;
                        phase <= ISSUE;
                    end
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
