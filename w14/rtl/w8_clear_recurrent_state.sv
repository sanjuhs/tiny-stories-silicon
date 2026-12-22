// Clear only the persistent per-pass state so a new story starts from the benchmark state.
module w8_clear_recurrent_state #(
    parameter int SRAM_BANKS = 14,
    parameter int CLEAR_WORDS = 11912,
    parameter bit RUNTIME_WORDS = 0,
    localparam int ADDR_BITS = 10 + $clog2(SRAM_BANKS)
) (
    input  logic clk,
    input  logic reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic [ADDR_BITS:0] start_words,
    output logic busy,
    output logic done_valid,
    input  logic done_ready,
    output logic done_error,
    output logic write_valid,
    input  logic write_ready,
    output logic [ADDR_BITS-1:0] write_address,
    input  logic resp_valid,
    output logic resp_ready,
    input  logic resp_error
);
    typedef enum logic [1:0] {IDLE, CLEAR, DONE} phase_t;
    phase_t phase;
    logic awaiting_ack;
    logic [ADDR_BITS:0] cursor;
    logic [ADDR_BITS:0] limit;
    localparam logic INVALID_SPAN = CLEAR_WORDS < 0 || CLEAR_WORDS > SRAM_BANKS * 1024;
    localparam logic [ADDR_BITS:0] CLEAR_LIMIT = (ADDR_BITS+1)'(CLEAR_WORDS);
    wire [ADDR_BITS:0] requested_words = RUNTIME_WORDS ? start_words : CLEAR_LIMIT;
    wire invalid_span = RUNTIME_WORDS ? requested_words > (ADDR_BITS+1)'(SRAM_BANKS * 1024) : INVALID_SPAN;
    wire receive_ack = resp_valid && resp_ready;
    wire send_write = write_valid && write_ready;

    assign start_ready = !reset && phase == IDLE;
    assign busy = !reset && phase == CLEAR;
    assign done_valid = !reset && phase == DONE;
    assign resp_ready = busy && awaiting_ack;
    assign write_address = cursor[ADDR_BITS-1:0];
    assign write_valid = busy && cursor < limit &&
                         (!awaiting_ack || (receive_ack && !resp_error));

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            cursor <= 0;
            limit <= 0;
            awaiting_ack <= 0;
            done_error <= 0;
        end else begin
            case (phase)
                IDLE: if (start_valid) begin
                    cursor <= 0;
                    limit <= requested_words;
                    awaiting_ack <= 0;
                    done_error <= invalid_span;
                    phase <= (requested_words == 0 || invalid_span) ? DONE : CLEAR;
                end
                CLEAR: begin
                    if (send_write) cursor <= cursor + 1'b1;
                    awaiting_ack <= send_write || (awaiting_ack && !receive_ack);
                    if (receive_ack && (resp_error || cursor == limit)) begin
                        done_error <= resp_error;
                        phase <= DONE;
                    end
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
