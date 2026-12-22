// Apply the frozen Q16 temperature and per-token bias before sampling.
module w14_q2_logit_calibration (
    input  logic clk, reset,
    input  logic in_valid,
    output logic in_ready,
    input  logic [11:0] in_token,
    input  logic signed [31:0] in_logit_q16,
    input  logic in_last,
    output logic out_valid,
    input  logic out_ready,
    output logic [11:0] out_token,
    output logic signed [31:0] out_logit_q16,
    output logic out_last, saturated
);
    typedef enum logic [1:0] {IDLE, SCALE, SEND} phase_t;
    phase_t phase;
    logic signed [31:0] alpha, bias;
    logic signed [63:0] product;
    logic signed [31:0] saved_bias;
    wire signed [48:0] integer_part = $signed({product[63], product[63:16]}) +
                                      $signed({{17{saved_bias[31]}}, saved_bias});
    wire round_up = product[15:0] > 16'h8000 || (product[15:0] == 16'h8000 && integer_part[0]);
    wire signed [48:0] rounded = integer_part + $signed({48'b0, round_up});

    assign in_ready = !reset && phase == IDLE;
    assign out_valid = !reset && phase == SEND;
    w14_frozen_q2_table coefficients (.token(in_token), .alpha, .bias);

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            out_token <= 0;
            out_logit_q16 <= 0;
            out_last <= 0;
            saturated <= 0;
        end else begin
            case (phase)
                IDLE: if (in_valid) begin
                    product <= in_logit_q16 * alpha;
                    saved_bias <= bias;
                    out_token <= in_token;
                    out_last <= in_last;
                    phase <= SCALE;
                end
                SCALE: begin
                    saturated <= rounded < -49'sd2147483648 || rounded > 49'sd2147483647;
                    if (rounded < -49'sd2147483648) out_logit_q16 <= 32'sh80000000;
                    else if (rounded > 49'sd2147483647) out_logit_q16 <= 32'sh7fffffff;
                    else out_logit_q16 <= rounded[31:0];
                    phase <= SEND;
                end
                SEND: if (out_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
