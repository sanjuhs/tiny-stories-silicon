module wkv_mac_pipelined #(
    parameter integer FRACTION = 16,
    parameter bit ALLOW_GROUP_OVERLAP = 1'b0,
    parameter bit EXPOSE_RAW_SUM = 1'b0
) (
    input  logic clk,
    input  logic reset,
    input  logic operand_valid,
    output logic operand_ready,
    input  logic operand_last,
    input  logic signed [31:0] left,
    input  logic signed [31:0] right,
    output logic result_valid,
    output logic signed [31:0] result,
    output logic signed [67:0] raw_result
);
    localparam integer SUM_WIDTH = 68;
    localparam integer LIMB_WIDTH = 17;
    typedef logic [SUM_WIDTH-1:0] word_t;

    function automatic word_t csa_sum(input word_t a, b, c);
        csa_sum = a ^ b ^ c;
    endfunction

    function automatic word_t csa_carry(input word_t a, b, c);
        csa_carry = ((a & b) | (b & c) | (a & c)) << 1;
    endfunction

    logic signed [31:0] right_operand;
    logic [31:0] left_operand;
    logic [1:0] byte_index;
    logic issuing, closes_group, group_closed;
    logic [2:0] round_gap;
    logic signed [4:0] nibble_lo, nibble_hi;
    logic [5:0] valid, last;
    logic [1:0] shift_bytes [0:4];
    logic signed [13:0] tile_lo [0:3];
    logic signed [13:0] tile_hi [0:3];
    word_t pieces [0:7];
    word_t level1 [0:5];
    word_t level2 [0:3];
    word_t level3 [0:2];
    word_t level4 [0:1];
    word_t aligned [0:1];
    word_t acc_sum, acc_carry, join_sum, join_carry, next_sum, next_carry;

    typedef enum logic [2:0] {WAIT_PRODUCT, PROPAGATE, CLASSIFY, ROUND_LOW, ROUND_HIGH} finish_t;
    finish_t finish;
    logic [1:0] limb_index;
    word_t prop_left, prop_right, full_sum;
    logic carry;
    logic [LIMB_WIDTH:0] limb;
    logic [31:0] quotient;
    logic round_up, saturate_high, saturate_low;
    logic [16:0] low_rounded;
    logic [15:0] upper_rounded;

    assign operand_ready = (!issuing || &byte_index) &&
                           (ALLOW_GROUP_OVERLAP ? (!operand_last || round_gap == 0) : !group_closed);
    assign nibble_lo = $signed({1'b0, left_operand[3:0]});
    assign nibble_hi = $signed({byte_index == 2'd3 && left_operand[7], left_operand[7:4]});
    assign join_sum = csa_sum(acc_sum, acc_carry, aligned[0]);
    assign join_carry = csa_carry(acc_sum, acc_carry, aligned[0]);
    assign next_sum = csa_sum(join_sum, join_carry, aligned[1]);
    assign next_carry = csa_carry(join_sum, join_carry, aligned[1]);

    for (genvar lane = 0; lane < 4; lane++) begin : digital_product
        wire signed [8:0] digit = $signed({lane == 3 && right_operand[31], right_operand[8 * lane +: 8]});
        always_ff @(posedge clk) begin
            tile_lo[lane] <= nibble_lo * digit;
            tile_hi[lane] <= nibble_hi * digit;
        end
        assign pieces[2 * lane] = {{(SUM_WIDTH-14){tile_lo[lane][13]}}, tile_lo[lane]} << (lane * 8);
        assign pieces[2 * lane + 1] = {{(SUM_WIDTH-14){tile_hi[lane][13]}}, tile_hi[lane]} << (lane * 8 + 4);
    end

    // Keep each reduction stage carry-save, including the sum across successive operands.
    always_ff @(posedge clk) begin
        level1[0] <= csa_sum(pieces[0], pieces[1], pieces[2]);
        level1[1] <= csa_carry(pieces[0], pieces[1], pieces[2]);
        level1[2] <= csa_sum(pieces[3], pieces[4], pieces[5]);
        level1[3] <= csa_carry(pieces[3], pieces[4], pieces[5]);
        level1[4] <= pieces[6];
        level1[5] <= pieces[7];
        level2[0] <= csa_sum(level1[0], level1[1], level1[2]);
        level2[1] <= csa_carry(level1[0], level1[1], level1[2]);
        level2[2] <= csa_sum(level1[3], level1[4], level1[5]);
        level2[3] <= csa_carry(level1[3], level1[4], level1[5]);
        level3[0] <= csa_sum(level2[0], level2[1], level2[2]);
        level3[1] <= csa_carry(level2[0], level2[1], level2[2]);
        level3[2] <= level2[3];
        level4[0] <= csa_sum(level3[0], level3[1], level3[2]);
        level4[1] <= csa_carry(level3[0], level3[1], level3[2]);
        aligned[0] <= level4[0] << {shift_bytes[4], 3'b0};
        aligned[1] <= level4[1] << {shift_bytes[4], 3'b0};
    end

    assign limb = {1'b0, prop_left[LIMB_WIDTH-1:0]} + {1'b0, prop_right[LIMB_WIDTH-1:0]} + {{LIMB_WIDTH{1'b0}}, carry};
    assign upper_rounded = quotient[31:16] + {15'b0, low_rounded[16]};

    always_ff @(posedge clk) begin
        if (reset) begin
            issuing <= 1'b0;
            byte_index <= 2'd0;
            group_closed <= 1'b0;
            round_gap <= 3'd0;
            valid <= '0;
            last <= '0;
            acc_sum <= '0;
            acc_carry <= '0;
            finish <= WAIT_PRODUCT;
            result_valid <= 1'b0;
            result <= '0;
            raw_result <= '0;
        end else begin
            valid <= {valid[4:0], issuing};
            last <= {last[4:0], issuing && &byte_index && closes_group};
            shift_bytes[0] <= byte_index;
            for (integer pipe = 1; pipe < 5; pipe++) shift_bytes[pipe] <= shift_bytes[pipe-1];
            result_valid <= 1'b0;
            if (round_gap != 0) round_gap <= round_gap - 1'b1;

            if (issuing) begin
                left_operand <= left_operand >> 8;
                byte_index <= byte_index + 1'b1;
                if (&byte_index) issuing <= 1'b0;
            end
            if (operand_valid && operand_ready) begin
                left_operand <= left;
                right_operand <= right;
                byte_index <= 2'd0;
                issuing <= 1'b1;
                closes_group <= operand_last;
                if (operand_last) begin
                    group_closed <= 1'b1;
                    // A new final product must leave eight clocks for the prior carry/round result.
                    round_gap <= 3'd7;
                end
            end

            case (finish)
                WAIT_PRODUCT: begin end
                PROPAGATE: begin
                    full_sum <= {limb[LIMB_WIDTH-1:0], full_sum[SUM_WIDTH-1:LIMB_WIDTH]};
                    prop_left <= prop_left >> LIMB_WIDTH;
                    prop_right <= prop_right >> LIMB_WIDTH;
                    carry <= limb[LIMB_WIDTH];
                    limb_index <= limb_index + 1'b1;
                    if (&limb_index) finish <= CLASSIFY;
                end
                CLASSIFY: begin
                    // Floor quotient plus the unsigned residual implements round-to-even for either sign.
                    quotient <= full_sum[FRACTION +: 32];
                    round_up <= full_sum[FRACTION-1] && ((|full_sum[FRACTION-2:0]) || full_sum[FRACTION]);
                    saturate_high <= !full_sum[SUM_WIDTH-1] && (|full_sum[SUM_WIDTH-2:FRACTION+31]);
                    saturate_low <= full_sum[SUM_WIDTH-1] && !(&full_sum[SUM_WIDTH-2:FRACTION+31]);
                    finish <= ROUND_LOW;
                end
                ROUND_LOW: begin
                    low_rounded <= {1'b0, quotient[15:0]} + {16'b0, round_up};
                    // A positive maximum plus one saturates instead of wrapping into a negative result.
                    saturate_high <= saturate_high || (round_up && quotient == 32'h7fffffff && !saturate_low);
                    finish <= ROUND_HIGH;
                end
                ROUND_HIGH: begin
                    if (saturate_low) result <= 32'sh80000000;
                    else if (saturate_high) result <= 32'sh7fffffff;
                    else result <= $signed({upper_rounded, low_rounded[15:0]});
                    if (EXPOSE_RAW_SUM) raw_result <= $signed(full_sum);
                    result_valid <= 1'b1;
                    group_closed <= 1'b0;
                    finish <= WAIT_PRODUCT;
                end
                default: finish <= WAIT_PRODUCT;
            endcase

            if (valid[5]) begin
                acc_sum <= last[5] ? '0 : next_sum;
                acc_carry <= last[5] ? '0 : next_carry;
                if (last[5]) begin
                    prop_left <= next_sum;
                    prop_right <= next_carry;
                    carry <= 1'b0;
                    limb_index <= 2'd0;
                    finish <= PROPAGATE;
                end
            end
        end
    end
endmodule
