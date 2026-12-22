// Connect Caravel's token commands to the W14 arithmetic stages. A block
// returns completion only after both attention and FFN have committed.
module w14_inference_schedule (
    input  logic clk, reset,
    input  logic command_valid,
    output logic command_ready,
    input  logic [1:0] command_operation,
    input  logic [3:0] command_pass,
    input  logic [11:0] command_token,
    input  logic [14:0] command_state_base,
    input  logic command_q5,
    output logic command_done_valid, command_done_error,
    input  logic command_done_ready,
    // Bit order from low to high is embedding, attention, FFN, logits.
    output logic [3:0] stage_start_valid,
    input  logic [3:0] stage_start_ready,
    input  logic [3:0] stage_done_valid, stage_done_error,
    output logic [3:0] stage_done_ready,
    output logic [2:0] block_index,
    output logic [11:0] token_id,
    output logic [12:0] state_base,
    output logic q5_state
);
    typedef enum logic [1:0] {IDLE, ISSUE, WAIT_STAGE, DONE} phase_t;
    typedef enum logic [1:0] {EMBED, ATTENTION, FFN, HEAD} stage_t;
    phase_t phase;
    stage_t stage;

    logic [14:0] expected_base;
    always_comb begin
        case (command_pass)
            4'd0: expected_base = 15'd0;
            4'd1: expected_base = 15'd865;
            4'd2: expected_base = 15'd1730;
            4'd3: expected_base = 15'd2595;
            4'd4: expected_base = 15'd3460;
            4'd5: expected_base = 15'd4453;
            default: expected_base = '1;
        endcase
    end
    wire bad_pass = command_operation == 1 &&
                    (command_pass >= 6 || command_state_base != expected_base || (command_q5 != (command_pass < 4)));

    assign command_ready = !reset && phase == IDLE;
    assign command_done_valid = !reset && phase == DONE;
    assign stage_start_valid = !reset && phase == ISSUE ? 4'b0001 << stage : 4'b0;
    assign stage_done_ready = !reset && phase == WAIT_STAGE ? 4'b0001 << stage : 4'b0;

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            stage <= EMBED;
            block_index <= 0;
            token_id <= 0;
            state_base <= 0;
            q5_state <= 0;
            command_done_error <= 0;
        end else begin
            case (phase)
                IDLE: if (command_valid) begin
                    block_index <= command_pass[2:0];
                    token_id <= command_token;
                    state_base <= command_state_base[12:0];
                    q5_state <= command_q5;
                    command_done_error <= bad_pass || command_operation == 3;
                    phase <= bad_pass || command_operation == 3 ? DONE : ISSUE;
                    case (command_operation)
                        0: stage <= EMBED;
                        1: stage <= ATTENTION;
                        default: stage <= HEAD;
                    endcase
                end
                ISSUE: if (stage_start_ready[stage]) phase <= WAIT_STAGE;
                WAIT_STAGE: if (stage_done_valid[stage]) begin
                    command_done_error <= stage_done_error[stage];
                    if (stage == ATTENTION && !stage_done_error[stage]) begin
                        stage <= FFN;
                        phase <= ISSUE;
                    end else phase <= DONE;
                end
                DONE: if (command_done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
