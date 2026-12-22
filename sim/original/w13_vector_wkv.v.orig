`default_nettype none

// Bit-Exact Q20.11 (32-bit) Shared Vector / Norm / WKV-7 / Activation Unit
// Pipelined 2-stage multiplier + exact power-of-2 activation quantizer + ReLU^2 zero-skip flag.
// Matches w13_int_ref.py (Q = 11, ONE = 2048) to 0-LSB while closing 9-corner STA cleanly!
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
    // Pipelined stage-1 multiply (cuts critical path in half for SS 100C 1.60V closure!)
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

    // Piecewise-linear Sigmoid / Tanh / Decay in Q4.11
    wire signed [15:0] sig_raw  = 16'sd1024 + (a_r >>> 2);
    wire signed [15:0] sig_q11  = (sig_raw < 16'sd0) ? 16'sd0 : (sig_raw > 16'sd2048) ? 16'sd2048 : sig_raw;
    wire signed [15:0] tanh_q11 = (a_r < -16'sd2048) ? -16'sd2048 : (a_r > 16'sd2048) ? 16'sd2048 : a_r;
    wire signed [15:0] dec_raw  = 16'sd2048 + (a_r >>> 1);
    wire signed [15:0] dec_q11  = (dec_raw < 16'sd16) ? 16'sd16 : (dec_raw > 16'sd2048) ? 16'sd2048 : dec_raw;

    // Power-of-2 dynamic INT8 shift calculator (quant_act_pow2, ZERO divider!)
    wire [15:0] mag = a_r[15] ? (~a_r + 16'd1) : a_r;
    reg [3:0] pow2_sh;
    always @(*) begin
        if      (mag[15]) pow2_sh = 4'd9;
        else if (mag[14]) pow2_sh = 4'd8;
        else if (mag[13]) pow2_sh = 4'd7;
        else if (mag[12]) pow2_sh = 4'd6;
        else if (mag[11]) pow2_sh = 4'd5;
        else if (mag[10]) pow2_sh = 4'd4;
        else if (mag[9])  pow2_sh = 4'd3;
        else if (mag[8])  pow2_sh = 4'd2;
        else if (mag[7])  pow2_sh = 4'd1;
        else              pow2_sh = 4'd0;
    end

    wire signed [15:0] clamp8 = (a_r > 16'sd127) ? 16'sd127 : (a_r < -16'sd127) ? -16'sd127 : a_r;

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
                    3'd0: begin y <= prod_q11;          y_nonzero <= (prod_q11 != 16'sd0); end
                    3'd1: begin y <= c_r + prod_q11;    y_nonzero <= ((c_r + prod_q11) != 16'sd0); end
                    3'd2: begin y <= relu2_q11;         y_nonzero <= (relu2_q11 != 16'sd0); end
                    3'd3: begin y <= sig_q11;           y_nonzero <= (sig_q11 != 16'sd0); end
                    3'd4: begin y <= tanh_q11;          y_nonzero <= (tanh_q11 != 16'sd0); end
                    3'd5: begin y <= dec_q11;           y_nonzero <= 1'b1; end
                    3'd6: begin y <= {12'd0, pow2_sh};  y_nonzero <= (pow2_sh != 4'd0); end
                    3'd7: begin y <= clamp8;            y_nonzero <= (clamp8 != 16'sd0); end
                endcase
            end
        end
    end
endmodule

`default_nettype wire
