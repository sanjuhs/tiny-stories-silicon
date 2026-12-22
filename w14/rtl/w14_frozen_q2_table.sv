// Public test substitute. Identity Q16 calibration for every token.
// The trained per-token table is deliberately absent from this release.
module w14_frozen_q2_table (
    input logic [11:0] token,
    output logic signed [31:0] alpha, bias
);
    assign alpha = 32'sd65536;
    assign bias  = 32'sd0;
endmodule
