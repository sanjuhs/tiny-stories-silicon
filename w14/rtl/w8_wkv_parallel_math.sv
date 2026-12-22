// Feed-forward arithmetic used by the row-overlapped WKV datapath.
module w8_wkv_csa_reduce #(
    parameter int WIDTH = 68,
    parameter int TERMS = 8,
    parameter int STAGES = 4
) (
    input  logic clk,
    input  logic [TERMS-1:0][WIDTH-1:0] terms,
    output logic [WIDTH-1:0] sum,
    output logic [WIDTH-1:0] carry
);
    function automatic integer terms_at(input integer index);
        integer count;
        begin
            count = TERMS;
            for (integer stage = 0; stage < index; stage++)
                count = (count / 3) * 2 + count % 3;
            terms_at = count;
        end
    endfunction

    logic [WIDTH-1:0] stage_value [0:STAGES][0:TERMS-1];
    for (genvar i = 0; i < TERMS; i++) begin : input_term
        assign stage_value[0][i] = terms[i];
    end

    for (genvar stage = 0; stage < STAGES; stage++) begin : reduce_stage
        localparam int TRIPLES = terms_at(stage) / 3;
        localparam int TAIL = terms_at(stage) % 3;
        for (genvar group = 0; group < TRIPLES; group++) begin : reduce_group
            wire [WIDTH-1:0] a = stage_value[stage][3 * group];
            wire [WIDTH-1:0] b = stage_value[stage][3 * group + 1];
            wire [WIDTH-1:0] c = stage_value[stage][3 * group + 2];
            always_ff @(posedge clk) begin
                stage_value[stage + 1][2 * group] <= a ^ b ^ c;
                stage_value[stage + 1][2 * group + 1] <= ((a & b) | (a & c) | (b & c)) << 1;
            end
        end
        for (genvar term = 0; term < TAIL; term++) begin : pass_tail
            always_ff @(posedge clk)
                stage_value[stage + 1][2 * TRIPLES + term] <= stage_value[stage][3 * TRIPLES + term];
        end
        for (genvar i = 2 * TRIPLES + TAIL; i < TERMS; i++) begin : unused
            assign stage_value[stage + 1][i] = '0;
        end
    end

    if (terms_at(STAGES) != 2)
        initial $fatal(1, "Expected exactly two terms after carry-save reduction");
    assign sum = stage_value[STAGES][0];
    assign carry = stage_value[STAGES][1];
endmodule

// Four short parallel limbs and one carry-lookahead stage.
module w8_wkv_carry_add #(
    parameter int LIMB_BITS = 17,
    localparam int WIDTH = 4 * LIMB_BITS
) (
    input  logic clk,
    input  logic [WIDTH-1:0] left,
    input  logic [WIDTH-1:0] right,
    output logic [WIDTH-1:0] result
);
    logic [3:0][LIMB_BITS:0] parts;
    logic [2:0] propagate;
    logic [3:0] carry;
    for (genvar limb = 0; limb < 4; limb++) begin : add_limb
        always_ff @(posedge clk) begin
            parts[limb] <= {1'b0, left[limb * LIMB_BITS +: LIMB_BITS]} +
                           {1'b0, right[limb * LIMB_BITS +: LIMB_BITS]};
            result[limb * LIMB_BITS +: LIMB_BITS] <=
                parts[limb][LIMB_BITS-1:0] + {{(LIMB_BITS-1){1'b0}}, carry[limb]};
        end
        if (limb < 3)
            assign propagate[limb] = &parts[limb][LIMB_BITS-1:0];
    end
    assign carry[0] = 1'b0;
    assign carry[1] = parts[0][LIMB_BITS];
    assign carry[2] = parts[1][LIMB_BITS] || (propagate[1] && parts[0][LIMB_BITS]);
    assign carry[3] = parts[2][LIMB_BITS] || (propagate[2] && parts[1][LIMB_BITS]) ||
                     (propagate[2] && propagate[1] && parts[0][LIMB_BITS]);
endmodule

module w8_wkv_signed_multiply (
    input  logic clk,
    input  logic signed [31:0] left,
    input  logic signed [31:0] right,
    output logic signed [63:0] product
);
    logic [15:0][63:0] terms;
    logic [63:0] sum, carry;

    for (genvar a = 0; a < 4; a++) begin : left_byte
        wire signed [8:0] lhs = $signed({a == 3 && left[31], left[8 * a +: 8]});
        for (genvar b = 0; b < 4; b++) begin : right_byte
            wire signed [8:0] rhs = $signed({b == 3 && right[31], right[8 * b +: 8]});
            logic signed [17:0] partial;
            always_ff @(posedge clk) partial <= lhs * rhs;
            assign terms[4 * a + b] = {{46{partial[17]}}, partial} << (8 * (a + b));
        end
    end

    w8_wkv_csa_reduce #(.WIDTH(64), .TERMS(16), .STAGES(6)) reduce (
        .clk, .terms, .sum, .carry
    );
    w8_wkv_carry_add #(.LIMB_BITS(16)) join_product (
        .clk, .left(sum), .right(carry), .result(product)
    );
endmodule

module w8_wkv_round_q16_pipe (
    input  logic clk,
    input  logic signed [67:0] raw,
    output logic signed [31:0] rounded
);
    logic [31:0] quotient;
    logic increment, positive_overflow, negative_overflow;
    logic [16:0] low_rounded;
    logic [15:0] high_base;
    logic positive_saturate, negative_saturate;

    always_ff @(posedge clk) begin
        quotient <= raw[47:16];
        increment <= raw[15] && ((|raw[14:0]) || raw[16]);
        positive_overflow <= !raw[67] && (|raw[66:47]);
        negative_overflow <= raw[67] && !(&raw[66:47]);

        low_rounded <= {1'b0, quotient[15:0]} + {16'b0, increment};
        high_base <= quotient[31:16];
        positive_saturate <= positive_overflow || (increment && quotient == 32'h7fff_ffff);
        negative_saturate <= negative_overflow;

        if (negative_saturate) rounded <= 32'sh8000_0000;
        else if (positive_saturate) rounded <= 32'sh7fff_ffff;
        else rounded <= $signed({high_base + {15'b0, low_rounded[16]}, low_rounded[15:0]});
    end
endmodule
