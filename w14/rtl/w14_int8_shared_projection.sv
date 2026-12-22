// The rank/vocabulary accumulator and recurrent dot engines use one scaler.
// Output rows retire in issue order. In the single-token schedule each
// projection phase consumes its results before the next phase starts.
module w14_int8_shared_projection #(
    parameter bit SHARE_SCALE = 1,
    parameter bit PAIR_VOCABULARY = 0
) (
    input  logic clk, reset,
    input  logic operand_valid,
    output logic operand_ready,
    input  logic operand_last,
    input  logic [15:0][7:0] activation, weight,
    // Pair mode consumes both halves on one handshake. In unpaired rank,
    // the extra weight and activation pins may be left unknown by the caller.
    input  logic operand_pair,
    input  logic [15:0][7:0] activation_extra,
    input  logic [15:0][3:0] weight_extra,
    input  logic [31:0] peak_q16,
    input  logic [23:0] row_scale_q24,
    output logic head_result_valid,
    input  logic head_result_ready,
    output logic signed [31:0] head_result_q16,
    output logic head_saturated,
    input  logic recurrent_valid,
    output logic recurrent_ready,
    input  logic signed [23:0] recurrent_dot,
    input  logic [31:0] recurrent_peak_q16,
    input  logic [23:0] recurrent_scale_q24,
    output logic recurrent_result_valid,
    input  logic recurrent_result_ready,
    output logic signed [31:0] recurrent_result_q16,
    output logic recurrent_saturated
);
    logic head_valid, head_ready;
    logic signed [23:0] head_dot;
    logic [31:0] head_peak;
    logic [23:0] head_scale;

    w14_int8_head_accumulate #(.PAIR_VOCABULARY(PAIR_VOCABULARY)) accumulate (
        .clk, .reset, .operand_valid, .operand_ready, .operand_last, .activation, .weight,
        .operand_pair, .activation_extra, .weight_extra, .peak_q16, .row_scale_q24,
        .dot_valid(head_valid), .dot_ready(head_ready),
        .queued_dot(head_dot), .queued_peak(head_peak), .queued_scale(head_scale)
    );

    if (SHARE_SCALE) begin : shared
        logic prefer_recurrent, launch_ready, result_valid, result_client, saturated;
        logic held_valid, held_recurrent;
        logic signed [31:0] result_q16;
        wire choose_recurrent = held_valid ? held_recurrent :
            recurrent_valid && (!head_valid || prefer_recurrent);
        wire launch_valid = !reset && (choose_recurrent ? recurrent_valid : head_valid);

        assign head_ready = launch_ready && !choose_recurrent;
        assign recurrent_ready = launch_ready && choose_recurrent;
        assign head_result_valid = result_valid && !result_client;
        assign recurrent_result_valid = result_valid && result_client;
        assign head_result_q16 = result_q16;
        assign recurrent_result_q16 = result_q16;
        assign head_saturated = saturated;
        assign recurrent_saturated = saturated;

        w14_row_scale_stream scale (
            .clk, .reset, .dot_valid(launch_valid), .dot_ready(launch_ready), .dot_client(choose_recurrent),
            .dot(choose_recurrent ? recurrent_dot : head_dot),
            .peak_q16(choose_recurrent ? recurrent_peak_q16 : head_peak),
            .row_scale_q24(choose_recurrent ? recurrent_scale_q24 : head_scale),
            .result_valid, .result_ready(result_client ? recurrent_result_ready : head_result_ready),
            .result_client, .result_q16, .saturated
        );
        always_ff @(posedge clk) begin
            if (reset) begin
                prefer_recurrent <= 0;
                held_valid <= 0;
                held_recurrent <= 0;
            end else if (launch_valid) begin
                // The source holds its data until ready. Retain its grant
                // until then, even if the other source becomes valid.
                held_valid <= !launch_ready;
                held_recurrent <= choose_recurrent;
                if (launch_ready) prefer_recurrent <= !choose_recurrent;
            end
        end
    end else begin : separate
        w14_row_scale_stream head (
            .clk, .reset, .dot_valid(head_valid), .dot_ready(head_ready), .dot_client(1'b0),
            .dot(head_dot), .peak_q16(head_peak), .row_scale_q24(head_scale),
            .result_valid(head_result_valid), .result_ready(head_result_ready),
            .result_client(), .result_q16(head_result_q16), .saturated(head_saturated)
        );
        w14_row_scale_stream recurrent (
            .clk, .reset, .dot_valid(recurrent_valid), .dot_ready(recurrent_ready), .dot_client(1'b1),
            .dot(recurrent_dot), .peak_q16(recurrent_peak_q16), .row_scale_q24(recurrent_scale_q24),
            .result_valid(recurrent_result_valid), .result_ready(recurrent_result_ready),
            .result_client(), .result_q16(recurrent_result_q16), .saturated(recurrent_saturated)
        );
    end
endmodule
