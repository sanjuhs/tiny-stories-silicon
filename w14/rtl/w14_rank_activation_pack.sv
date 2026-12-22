// Collect the 128 rank rows and quantize against their common absolute peak.
module w14_rank_activation_pack (
    input  logic clk, reset, restart,
    input  logic rank_valid,
    input  logic signed [31:0] rank_q16,
    output logic store_valid,
    output logic [6:0] store_index, read_index,
    input  logic signed [31:0] read_q16,
    input  logic [2:0] beat,
    output logic ready,
    output logic [31:0] peak_q16,
    output logic [127:0] activation, activation_next
);
    typedef enum logic [1:0] {COLLECT, QUANTIZE, COMPLETE} phase_t;
    phase_t phase;
    logic [6:0] collected, retired;
    logic [7:0] issued;
    logic [127:0] packed_beats [8];
    logic value_ready, code_valid;
    logic signed [7:0] code;
    wire quantize = phase == QUANTIZE;
    wire [31:0] magnitude = rank_q16[31] ? -$unsigned(rank_q16) : $unsigned(rank_q16);

    assign ready = !reset && phase == COMPLETE;
    assign store_valid = !reset && !restart && phase == COLLECT && rank_valid;
    assign store_index = collected;
    assign read_index = issued[6:0];
    assign activation = packed_beats[beat];
    assign activation_next = packed_beats[beat + 3'd1];

    w14_activation_quantize_stream quantizer (
        .clk, .reset(reset || restart), .value_valid(quantize && !issued[7]), .value_ready,
        .value_q16(read_q16), .peak_q16,
        .code_valid, .code_ready(1'b1), .code_i8(code)
    );

    always_ff @(posedge clk) begin
        if (reset || restart) begin
            phase <= COLLECT;
            collected <= 0;
            issued <= 0;
            retired <= 0;
            peak_q16 <= 0;
        end else if (store_valid) begin
            if (magnitude > peak_q16) peak_q16 <= magnitude;
            collected <= collected + 1'b1;
            if (&collected) phase <= QUANTIZE;
        end else if (quantize) begin
            if (!issued[7] && value_ready) issued <= issued + 1'b1;
            if (code_valid) begin
                packed_beats[retired[6:4]][{retired[3:0], 3'b0} +: 8] <= code;
                retired <= retired + 1'b1;
                if (&retired) phase <= COMPLETE;
            end
        end
    end
endmodule
