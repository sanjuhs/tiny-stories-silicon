// Broadcast signed INT8 activations to eight Huffman rows and retire their
// signed dots and captured scale metadata to the shared row scaler.
// Error completion can consume less than the declared activation span. The
// feeder must discard the remaining activations before the next command.
module w14_raw99_huffman_dot #(
    parameter bit PAIR_WEIGHTS = 1
) (
    input  logic clk, reset, abort,
    input  logic start_valid,
    output logic start_ready,
    input  logic [15:0] row_symbols,
    input  logic [63:0] lengths,
    input  logic [7:0][20:0] row_begin, row_end,
    input  logic [7:0][23:0] row_scale_q24,
    input  logic [31:0] peak_q16,
    input  logic activation_valid,
    output logic activation_ready,
    input  logic signed [7:0] activation, next_activation,
    output logic dot_valid,
    input  logic dot_ready,
    output logic signed [23:0] dot,
    output logic [23:0] dot_scale_q24,
    output logic [31:0] dot_peak_q16,
    output logic done_valid,
    input  logic done_ready,
    output logic done_error,
    output logic [218:0] prefetch_command,
    input  logic [272:0] prefetch_response
);
    typedef enum logic [1:0] {IDLE, DECODE, EMIT, DONE} phase_t;
    phase_t phase;
    logic decoder_ready, decoder_cancel, decoder_done, decoder_error;
    logic [7:0] weight_valid;
    logic [7:0][3:0] weight_i4, next_weight_i4;
    logic [7:0][23:0] accum, scales;
    logic [2:0] lane_out;
    wire invalid_command = abort || row_symbols > 960 || peak_q16 > 32'h80000000;
    wire accept_start = start_valid && start_ready;
    wire accept_activation = activation_valid && activation_ready;

    assign start_ready = !reset && phase == IDLE && decoder_ready;
    assign activation_ready = !reset && phase == DECODE && !decoder_cancel && (&weight_valid);
    assign dot_valid = !reset && phase == EMIT;
    assign dot = $signed(accum[lane_out]);
    assign dot_scale_q24 = scales[lane_out];
    assign done_valid = !reset && phase == DONE;

    w14_raw99_huffman_rows #(.PAIR_WEIGHTS(PAIR_WEIGHTS)) rows (
        .clk, .reset, .abort, .start_valid(accept_start && !invalid_command), .start_ready(decoder_ready),
        .row_symbols, .lengths, .row_begin, .row_end,
        .weight_valid, .weight_ready({8{accept_activation}}), .weight_i4, .next_weight_i4,
        .group_cancel(decoder_cancel), .done_valid(decoder_done), .done_ready(phase == DECODE),
        .done_error(decoder_error),
        .prefetch_command, .prefetch_response
    );

    for (genvar lane = 0; lane < 8; ++lane) begin : multiply
        wire signed [11:0] first = activation * $signed(weight_i4[lane]);
        wire signed [11:0] second = PAIR_WEIGHTS ?
            next_activation * $signed(next_weight_i4[lane]) : 12'sd0;
        always_ff @(posedge clk) begin
            if (reset || accept_start) accum[lane] <= '0;
            else if (accept_activation) accum[lane] <= $signed(accum[lane]) + 24'(first) + 24'(second);
        end
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            lane_out <= 0;
            done_error <= 1'b0;
        end else begin
            case (phase)
                IDLE: if (accept_start) begin
                    scales <= row_scale_q24;
                    dot_peak_q16 <= peak_q16;
                    lane_out <= 0;
                    done_error <= invalid_command;
                    phase <= invalid_command ? DONE : DECODE;
                end
                DECODE: if (decoder_done) begin
                    done_error <= decoder_error;
                    phase <= decoder_error ? DONE : EMIT;
                end
                EMIT: if (dot_ready) begin
                    lane_out <= lane_out + 1'b1;
                    if (abort) done_error <= 1'b1;
                    if (abort || lane_out == 7) phase <= DONE;
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
