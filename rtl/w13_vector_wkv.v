`default_nettype none

// Registered vector operations with 11 fractional bits. The accumulator
// uses the full product. The vector result uses a truncated 16-bit slice.
module w13_vector_wkv (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               en,
    input  wire [2:0]         op,          // 0=MAC_Q11, 1=MIX_Q11, 2=RELU2_Q11, 3=SIGMOID, 4=TANH, 5=DECAY, 6=QUANT_POW2, 7=CLAMP8
    input  wire               acc_clr,
    input  wire signed [15:0] a,
    input  wire signed [15:0] b,
    input  wire signed [15:0] c,
    output reg  signed [31:0] acc,
    output reg  signed [15:0] y,
    output reg                y_nonzero
);
    // Capture operands and opcode together. An idle cycle still drains
    // the preceding operation. acc_clr acts at writeback, without a delay.
    reg signed [31:0] prod_r;
    reg signed [15:0] a_r, c_r;
    reg [2:0]         op_r;
    reg               en_r;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            prod_r <= 32'sd0;
            a_r    <= 16'sd0;
            c_r    <= 16'sd0;
            op_r   <= 3'd0;
            en_r   <= 1'b0;
        end else begin
            prod_r <= a * b;
            a_r    <= a;
            c_r    <= c;
            op_r   <= op;
            en_r   <= en;
        end
    end

    wire signed [15:0] prod_q11 = prod_r[26:11];

    // Bit-exact ReLU^2 in Q4.11: max(a, 0)^2 >> 11
    wire signed [15:0] a_pos = a_r[15] ? 16'sd0 : a_r;
    wire [31:0] relu2_sq = a_pos * a_pos;
    wire signed [15:0] relu2_q11 = (|relu2_sq[31:26]) ? 16'sd32767 : {1'b0, relu2_sq[25:11]};

    function automatic signed [15:0] clamp;
        input signed [15:0] value, low, high;
        begin
            clamp = value < low ? low : value > high ? high : value;
        end
    endfunction

    // Keep seven magnitude bits. Scanning upwards leaves the highest set bit.
    wire [15:0] mag = a_r[15] ? (~a_r + 16'd1) : a_r;
    reg [3:0] pow2_sh;
    integer bit_index;
    always @(*) begin
        pow2_sh = 0;
        for (bit_index = 7; bit_index <= 15; bit_index = bit_index + 1)
            if (mag[bit_index]) pow2_sh = bit_index[3:0] - 4'd6;
    end

    // Compute the flag after 16-bit truncation, including on MIX overflow.
    function automatic [16:0] with_flag;
        input [15:0] value;
        begin
            with_flag = {|value, value};
        end
    endfunction

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc       <= 32'sd0;
            y         <= 16'sd0;
            y_nonzero <= 1'b0;
        end else begin
            if (acc_clr)
                acc <= 32'sd0;
            else if (en_r && op_r == 3'd0)
                acc <= acc + prod_r;

            if (en_r) begin
                case (op_r)
                    3'd0: {y_nonzero, y} <= with_flag(prod_q11);
                    3'd1: {y_nonzero, y} <= with_flag(c_r + prod_q11);
                    3'd2: {y_nonzero, y} <= with_flag(relu2_q11);
                    3'd3: {y_nonzero, y} <= with_flag(clamp(16'sd1024 + (a_r >>> 2), 0, 2048));
                    3'd4: {y_nonzero, y} <= with_flag(clamp(a_r, -2048, 2048));
                    3'd5: {y_nonzero, y} <= {1'b1, clamp(16'sd2048 + (a_r >>> 1), 16, 2048)};
                    3'd6: {y_nonzero, y} <= with_flag({12'd0, pow2_sh});
                    3'd7: {y_nonzero, y} <= with_flag(clamp(a_r, -127, 127));
                endcase
            end
        end
    end
endmodule

`default_nettype wire
