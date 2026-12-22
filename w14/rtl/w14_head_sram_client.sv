// Start both tied output projections from a live normalized SRAM vector.
// The shared head packs its own rank results for the vocabulary scan.
module w14_head_sram_client (
    input  logic clk, reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic [12:0] normalized_base,
    output logic select_valid, select_bulk,
    input  logic select_ready,
    output logic head_start_valid, head_start_rank,
    input  logic head_start_ready, head_error,
    input  logic [3:0] head_operand_index,
    output logic [15:0][7:0] head_activation,
    output logic [31:0] head_peak_q16,
    input  logic head_result_valid, head_result_saturated,
    output logic head_result_ready,
    input  logic signed [31:0] head_result_q16,
    output logic logit_valid,
    input  logic logit_ready,
    output logic [11:0] logit_token,
    output logic signed [31:0] logit_q16,
    output logic logit_last,
    output logic done_valid, done_error,
    input  logic done_ready,
    output logic [61:0] pack_request,
    input  logic [2:0] pack_status,
    input  logic [15:0][7:0] pack_activation,
    input  logic [31:0] pack_peak
);
    typedef enum logic [3:0] {
        IDLE, START_PACK, PACK, SELECT_HEAD, START_RANK, RANK,
        START_VOCAB, VOCAB, SELECT_BULK, DONE
    } phase_t;
    phase_t phase;
    logic [12:0] source;
    logic pack_ready, pack_done, pack_error;
    logic [12:0] rows_received;
    logic logit_held;
    wire failed_result = done_error || head_error || head_result_saturated;
    wire taking = head_result_valid && head_result_ready;

    assign start_ready = !reset && phase == IDLE;
    assign done_valid = !reset && phase == DONE;
    assign select_valid = !reset && (phase == SELECT_HEAD || phase == SELECT_BULK);
    assign select_bulk = phase == SELECT_BULK;
    assign head_start_valid = !reset && (phase == START_RANK || phase == START_VOCAB);
    assign head_start_rank = phase == START_RANK || phase == RANK;
    assign head_result_ready = !reset && (phase == RANK ||
        (phase == VOCAB && (logit_ready || (failed_result && !logit_held))));
    assign logit_valid = !reset && phase == VOCAB && head_result_valid && (!failed_result || logit_held);
    assign logit_token = rows_received[11:0];
    assign logit_q16 = head_result_q16;
    assign logit_last = rows_received == 13'd4095;

    assign pack_request = {phase == START_PACK, done_valid && done_ready, source,
                           9'd256, 1'b0, 32'd0, head_operand_index, phase == PACK};
    assign {pack_ready, pack_done, pack_error} = pack_status;
    assign head_activation = pack_activation;
    assign head_peak_q16 = pack_peak;

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            rows_received <= 0;
            done_error <= 0;
            logit_held <= 0;
        end else begin
            logit_held <= logit_valid && !logit_ready;
            if (taking) rows_received <= rows_received + 1'b1;
            case (phase)
                IDLE: if (start_valid) begin
                    source <= normalized_base;
                    done_error <= 0;
                    phase <= START_PACK;
                end
                START_PACK: if (pack_ready) phase <= PACK;
                PACK: if (pack_done) begin
                    done_error <= pack_error;
                    phase <= pack_error ? DONE : SELECT_HEAD;
                end
                SELECT_HEAD: if (select_ready) phase <= START_RANK;
                START_RANK: if (head_start_ready) begin
                    rows_received <= 0;
                    phase <= RANK;
                end
                RANK: begin
                    if (head_error || (taking && head_result_saturated)) done_error <= 1;
                    if (head_start_ready) begin
                        done_error <= done_error || head_error || rows_received != 128;
                        phase <= done_error || head_error || rows_received != 128 ? SELECT_BULK : START_VOCAB;
                    end
                end
                START_VOCAB: if (head_start_ready) begin
                    rows_received <= 0;
                    phase <= VOCAB;
                end
                VOCAB: begin
                    if (head_error || (taking && head_result_saturated)) done_error <= 1;
                    if (head_start_ready) begin
                        done_error <= done_error || head_error || rows_received != 4096;
                        phase <= SELECT_BULK;
                    end
                end
                SELECT_BULK: if (select_ready) phase <= DONE;
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
