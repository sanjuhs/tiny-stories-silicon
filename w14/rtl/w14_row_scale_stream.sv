// Shared W14 row reconstruction. Each accepted dot reserves an output slot
// until retirement, so the arithmetic pipeline never sees result backpressure.
module w14_row_scale_stream (
    input  logic clk, reset,
    input  logic dot_valid,
    output logic dot_ready,
    input  logic dot_client,
    input  logic signed [23:0] dot,
    input  logic [31:0] peak_q16,
    input  logic [23:0] row_scale_q24,
    output logic result_valid,
    input  logic result_ready,
    output logic result_client,
    output logic signed [31:0] result_q16,
    output logic saturated
);
    localparam int DEPTH = 16;
    typedef struct packed {
        logic client, negative;
        logic [23:0] scale;
    } metadata_t;
    typedef struct packed {
        logic client, saturated;
        logic signed [31:0] value;
    } result_t;

    logic [1:0] interval;
    logic [4:0] outstanding, available;
    logic [3:0] write_at, read_at;
    result_t fifo [DEPTH];
    logic admitted;
    logic [31:0] admitted_peak;
    logic [23:0] admitted_magnitude;
    metadata_t admitted_metadata;
    logic [55:0] numerator [0:8];
    logic [55:0] quotient [0:8];
    logic [6:0] remainder [0:8];
    wire [8:0] divided_valid;
    metadata_t metadata [0:8];
    logic [71:0] weighted;
    logic weighted_valid, weighted_client, weighted_negative;
    result_t finished;
    logic finished_valid;

    assign dot_ready = !reset && interval == 0 && outstanding < 5'(DEPTH);
    assign result_valid = !reset && available != 0;
    assign {result_client, saturated, result_q16} = fifo[read_at];
    wire launch = dot_valid && dot_ready;
    wire retire = result_valid && result_ready;

    wire [23:0] magnitude = dot[23] ? -$unsigned(dot) : $unsigned(dot);
    // Capture payload freely and qualify it with the accepted transaction.
    // This keeps public reset and credit logic off the multiplier's input mux.
    always_ff @(posedge clk) begin
        admitted <= launch;
        admitted_peak <= peak_q16;
        admitted_magnitude <= magnitude;
        admitted_metadata <= '{dot_client, dot[23], row_scale_q24};
    end

    w14_row_scale_product #(.DIGITS(2)) reconstruct (
        .clk, .reset, .launch(admitted), .left(admitted_peak), .right(admitted_magnitude),
        .valid(divided_valid[0]), .product(numerator[0])
    );
    w8_wkv_v2_tag #(.DEPTH(9), .WIDTH($bits(metadata_t))) reconstruct_metadata (
        .clk, .reset, .in_valid(admitted), .in_tag(admitted_metadata),
        .out_valid(), .out_tag(metadata[0])
    );

    // In radix 128, 128*r + digit = 127*r + (r + digit).
    assign quotient[0] = '0;
    assign remainder[0] = '0;
    for (genvar stage = 0; stage < 8; stage++) begin : divide
        logic advanced;
        wire [7:0] digit_sum = {1'b0, remainder[stage]} + {1'b0, numerator[stage][55:49]};
        wire carry = digit_sum >= 8'd127;
        wire [7:0] adjusted = carry ? digit_sum - 8'd127 : digit_sum;
        wire [6:0] digit = remainder[stage] + {6'd0, carry};
        assign divided_valid[stage+1] = advanced;
        always_ff @(posedge clk) begin
            advanced <= !reset && divided_valid[stage];
            numerator[stage+1] <= {numerator[stage][48:0], 7'd0};
            quotient[stage+1] <= {quotient[stage][48:0], digit};
            remainder[stage+1] <= adjusted[6:0];
            metadata[stage+1] <= metadata[stage];
        end
    end

    // Q16 input magnitude is at most 2^31, so the quotient fits in 48 bits.
    wire [47:0] reconstructed = quotient[8][47:0] + {47'd0, remainder[8] >= 7'd64};
    w14_row_scale_product #(.DIGITS(3)) apply_scale (
        .clk, .reset, .launch(divided_valid[8]), .left(reconstructed), .right(metadata[8].scale),
        .valid(weighted_valid), .product(weighted)
    );
    w8_wkv_v2_tag #(.DEPTH(10), .WIDTH(2)) apply_metadata (
        .clk, .reset, .in_valid(divided_valid[8]), .in_tag({metadata[8].client, metadata[8].negative}),
        .out_valid(), .out_tag({weighted_client, weighted_negative})
    );
    wire [23:0] fraction = weighted[23:0];
    wire increment = fraction > 24'h800000 || (fraction == 24'h800000 && weighted[24]);
    wire [32:0] rounded = {1'b0, weighted[55:24]} + {32'd0, increment};
    wire [32:0] limit = weighted_negative ? 33'd2147483648 : 33'd2147483647;
    wire clipped = (|weighted[71:56]) || rounded > limit;
    wire signed [31:0] value = clipped ? (weighted_negative ? 32'sh80000000 : 32'sh7fffffff) :
                              (weighted_negative ? -$signed(rounded[31:0]) : $signed(rounded[31:0]));

    always_ff @(posedge clk) begin
        finished <= '{weighted_client, clipped, value};
        finished_valid <= !reset && weighted_valid;
        if (reset) begin
            interval <= 0;
            outstanding <= 0;
            available <= 0;
            write_at <= 0;
            read_at <= 0;
        end else begin
            if (launch) interval <= 2;
            else if (interval != 0) interval <= interval - 1'b1;
            if (launch != retire) outstanding <= launch ? outstanding + 1'b1 : outstanding - 1'b1;
            if (finished_valid != retire) available <= finished_valid ? available + 1'b1 : available - 1'b1;
            if (finished_valid) begin
                fifo[write_at] <= finished;
                write_at <= write_at + 1'b1;
            end
            if (retire) read_at <= read_at + 1'b1;
        end
    end

`ifndef SYNTHESIS
    always_ff @(posedge clk) if (!reset && launch) assert (peak_q16 <= 32'h80000000);
`endif
endmodule

// The two- and three-digit multipliers issue one 16x24 digit per clock.
// The caller spaces launches at least DIGITS clocks apart.
module w14_row_scale_product #(
    parameter int DIGITS = 2,
    localparam int PRODUCT_BITS = 16 * DIGITS + 24
) (
    input  logic clk, reset, launch,
    input  logic [16*DIGITS-1:0] left,
    input  logic [23:0] right,
    output logic valid,
    output logic [PRODUCT_BITS-1:0] product
);
    logic [1:0] index;
    logic [16*(DIGITS-1)-1:0] tail;
    logic [23:0] saved_right;
    wire [15:0] digit = launch ? left[15:0] : tail[15:0];
    wire [23:0] digit_right = launch ? right : saved_right;
    wire [1:0] digit_index = launch ? 2'd0 : index;
    logic [3:0][39:0] terms;
    logic [39:0] digit_sum, digit_carry, resolved;
    logic digit_valid;
    logic [1:0] resolved_index;
    logic [PRODUCT_BITS-1:0] term, sum, carry;

    for (genvar a = 0; a < 2; a++) begin : left_byte
        for (genvar b = 0; b < 2; b++) begin : right_limb
            logic [19:0] partial;
            always_ff @(posedge clk) partial <= digit[a*8 +:8] * digit_right[b*12 +:12];
            assign terms[2*a+b] = 40'(partial) << (8*a + 12*b);
        end
    end
    w8_wkv_csa_reduce #(.WIDTH(40), .TERMS(4), .STAGES(2)) digit_reduce (
        .clk, .terms, .sum(digit_sum), .carry(digit_carry)
    );
    w8_wkv_carry_add #(.LIMB_BITS(10)) digit_add (
        .clk, .left(digit_sum), .right(digit_carry), .result(resolved)
    );
    w8_wkv_v2_tag #(.DEPTH(5), .WIDTH(2)) digit_tag (
        .clk, .reset, .in_valid(launch || index != 0), .in_tag(digit_index),
        .out_valid(digit_valid), .out_tag(resolved_index)
    );
    always_comb begin
        term = 0;
        for (int i = 0; i < DIGITS; i++)
            if (resolved_index == 2'(i)) term |= PRODUCT_BITS'(resolved) << (16*i);
    end
    w8_wkv_carry_add #(.LIMB_BITS(PRODUCT_BITS/4)) product_add (
        .clk, .left(sum), .right(carry), .result(product)
    );
    w8_wkv_v2_tag #(.DEPTH(3), .WIDTH(1)) product_tag (
        .clk, .reset, .in_valid(digit_valid && resolved_index == 2'(DIGITS-1)),
        .in_tag(1'b0), .out_valid(valid), .out_tag()
    );

    always_ff @(posedge clk) begin
        if (reset) index <= 0;
        else if (launch) begin
            index <= 1;
            tail <= left[16*DIGITS-1:16];
            saved_right <= right;
        end else if (index != 0) begin
            index <= index == 2'(DIGITS-1) ? 2'd0 : index + 1'b1;
            tail <= tail >> 16;
        end
        if (digit_valid) begin
            sum <= resolved_index == 0 ? term : sum ^ carry ^ term;
            carry <= resolved_index == 0 ? '0 : ((sum & carry) | (sum & term) | (carry & term)) << 1;
        end
    end

`ifndef SYNTHESIS
    always_ff @(posedge clk) if (!reset && launch) assert (index == 0);
`endif
endmodule
