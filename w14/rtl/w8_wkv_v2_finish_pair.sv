// Four update sums arrive once every three product groups. Two serial pairs
// leave at least one resolve issue slot for a pending delta or projection.
module w8_wkv_v2_finish_pair #(
    parameter int TAG_BITS = 6,
    parameter bit FAST_FINISH = 1
) (
    input logic clk,
    input logic reset,
    input logic quartet_valid,
    input logic [TAG_BITS-1:0] quartet_in_tag,
    input logic [3:0][67:0] quartet_sum, quartet_carry,
    input logic dot_valid,
    input logic [TAG_BITS-1:0] dot_in_tag,
    input logic [67:0] dot_sum, dot_carry,
    output logic updated_valid,
    output logic [TAG_BITS-1:0] updated_tag,
    output logic [3:0][31:0] updated,
    output logic rounded_dot_valid,
    output logic [TAG_BITS-1:0] rounded_dot_tag,
    output logic signed [31:0] rounded_dot
);
    logic quartet_pending, high_pair, dot_pending;
    logic [TAG_BITS-1:0] pending_quartet_tag, pending_dot_tag, result_tag;
    logic [3:0][67:0] sums, carries;
    logic [67:0] pending_dot_sum, pending_dot_carry;
    logic [1:0][31:0] pair, held_pair;
    logic resolved_valid, is_dot, is_high_pair;
    wire take_dot = !quartet_pending && dot_pending;

    for (genvar lane = 0; lane < 2; lane++) begin : resolve_pair
        wire [1:0] element = {high_pair, 1'(lane)};
        wire [67:0] left = quartet_pending ? sums[element] : pending_dot_sum;
        wire [67:0] right = quartet_pending ? carries[element] : pending_dot_carry;
        logic [67:0] raw;
        w8_wkv_carry_add carry_finish (.clk, .left, .right, .result(raw));
        if (FAST_FINISH) begin : direct_round
            w8_wkv_v2_round1 round_finish (.clk, .raw, .rounded(pair[lane]));
        end else begin : split_round
            w8_wkv_round_q16_pipe round_finish (.clk, .raw, .rounded(pair[lane]));
        end
    end

    w8_wkv_v2_tag #(.DEPTH(FAST_FINISH ? 3 : 5), .WIDTH(TAG_BITS + 2)) tag_pipe (
        .clk, .reset, .in_valid(quartet_pending || dot_pending),
        .in_tag({take_dot, high_pair, quartet_pending ? pending_quartet_tag : pending_dot_tag}),
        .out_valid(resolved_valid), .out_tag({is_dot, is_high_pair, result_tag})
    );

    assign updated_valid = resolved_valid && !is_dot && is_high_pair;
    assign updated_tag = result_tag;
    assign updated = {pair, held_pair};
    assign rounded_dot_valid = resolved_valid && is_dot;
    assign rounded_dot_tag = result_tag;
    assign rounded_dot = pair[0];

    always_ff @(posedge clk) begin
        if (reset) begin
            quartet_pending <= 0;
            high_pair <= 0;
            dot_pending <= 0;
        end else begin
            if (quartet_pending) begin
                high_pair <= !high_pair;
                if (high_pair) quartet_pending <= 0;
            end
            if (quartet_valid) begin
                quartet_pending <= 1;
                high_pair <= 0;
            end
            if (take_dot) dot_pending <= 0;
            if (dot_valid) dot_pending <= 1;
        end

        if (quartet_valid) begin
            sums <= quartet_sum;
            carries <= quartet_carry;
            pending_quartet_tag <= quartet_in_tag;
        end
        if (dot_valid) begin
            pending_dot_sum <= dot_sum;
            pending_dot_carry <= dot_carry;
            pending_dot_tag <= dot_in_tag;
        end
        if (resolved_valid && !is_dot && !is_high_pair) held_pair <= pair;
    end

`ifdef W8_WKV_PROTOCOL_CHECKS
    logic [1:0] quartet_gap, dot_gap;
    logic low_pair_valid;
    logic [TAG_BITS-1:0] low_pair_tag;
    always_ff @(posedge clk) begin
        if (reset) begin
            quartet_gap <= 0;
            dot_gap <= 0;
            low_pair_valid <= 0;
        end else begin
            if (quartet_valid) begin
                if (quartet_gap != 0 || (quartet_pending && !high_pair))
                    $fatal(1, "WKV update quartets arrived too close for the pair reducer");
                quartet_gap <= 2;
            end else if (quartet_gap != 0) quartet_gap <= quartet_gap - 1'b1;
            if (dot_valid) begin
                if (dot_gap != 0 || (dot_pending && !take_dot))
                    $fatal(1, "WKV dot results arrived too close for the pair reducer");
                dot_gap <= 3;
            end else if (dot_gap != 0) dot_gap <= dot_gap - 1'b1;

            if (resolved_valid && !is_dot) begin
                if (is_high_pair) begin
                    if (!low_pair_valid || result_tag !== low_pair_tag)
                        $fatal(1, "WKV resolver paired update words from different quartets");
                    low_pair_valid <= 0;
                end else begin
                    if (low_pair_valid) $fatal(1, "WKV resolver overwrote an unmatched lower pair");
                    low_pair_tag <= result_tag;
                    low_pair_valid <= 1;
                end
            end
        end
    end
`endif
endmodule
