// Reuse the pipelined WKV multiplier and carry-save reducer for fixed-point vocabulary rows.
module w8_wide_projection_dot (
    input  logic clk,
    input  logic reset,
    input  logic operand_valid,
    output logic operand_ready,
    input  logic operand_last,
    input  logic signed [31:0] left,
    input  logic signed [31:0] right,
    output logic result_valid,
    input  logic result_ready,
    output logic signed [67:0] result
);
    logic mac_ready, mac_result_valid, group_in_flight, pending_result;
    logic signed [67:0] mac_result;
    wire accept_operands = !reset && !group_in_flight && (!pending_result || result_ready);

    assign operand_ready = accept_operands && mac_ready;
    assign result_valid = !reset && pending_result;

    wkv_mac_pipelined #(.EXPOSE_RAW_SUM(1)) mac (
        .clk, .reset, .operand_valid(operand_valid && accept_operands), .operand_ready(mac_ready),
        .operand_last, .left, .right, .result_valid(mac_result_valid), .result(), .raw_result(mac_result)
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            group_in_flight <= 0;
            pending_result <= 0;
            result <= 0;
        end else begin
            if (operand_valid && operand_ready && operand_last) group_in_flight <= 1;
            if (pending_result && result_ready) pending_result <= 0;
            if (mac_result_valid) begin
                group_in_flight <= 0;
                pending_result <= 1;
                result <= mac_result;
            end
        end
    end
endmodule
