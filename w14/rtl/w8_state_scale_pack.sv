// Pack round-to-nearest-even FP16(absmax(Q16) / qmax) for recurrent state SRAM.
module w8_state_scale_pack (
    input  logic clk,
    input  logic reset,
    input  logic peak_valid,
    output logic peak_ready,
    input  logic [31:0] peak_q16,
    input  logic [3:0] bits,
    output logic scale_valid,
    input  logic scale_ready,
    output logic [15:0] scale_fp16,
    output logic [39:0] scale_q24,
    output logic format_error
);
    typedef enum logic [2:0] {IDLE, FIND_EXPONENT, CHOOSE_SPACING, START_DIVIDE,
                              DIVIDE, ROUND, ENCODE, SEND} phase_t;
    phase_t phase;
    logic [6:0] qmax;
    logic [2:0] qmax_log;
    logic [31:0] peak;
    logic [5:0] lead, approximate, spacing;
    logic [39:0] shift_threshold;
    logic [39:0] divisor, remainder;
    logic [49:0] trial;
    logic [10:0] quotient;
    logic [3:0] steps;
    logic [11:0] mantissa;

    wire [5:0] actual = {peak, 8'b0} < shift_threshold ? approximate - 1'b1 : approximate;
    wire [39:0] shifted_divisor = {33'b0, qmax} << spacing;
    wire [20:0] difference_low = {1'b0, remainder[19:0]} - {1'b0, trial[19:0]};
    wire [20:0] difference_high = {1'b0, remainder[39:20]} - {1'b0, trial[39:20]};
    wire [19:0] difference_high_borrow = remainder[39:20] + ~trial[39:20];
    wire high_equal = remainder[39:20] == trial[39:20];
    wire take_trial = trial[49:40] == 0 && !difference_high[20] && !(high_equal && difference_low[20]);
    wire [19:0] next_high = difference_low[20] ? difference_high_borrow : difference_high[19:0];
    wire [40:0] twice_remainder = {remainder, 1'b0};
    wire [40:0] full_divisor = {1'b0, divisor};
    wire round_up = twice_remainder > full_divisor || (twice_remainder == full_divisor && quotient[0]);

    assign peak_ready = phase == IDLE && !reset;
    assign scale_valid = phase == SEND && !reset;

    always_comb begin
        // The nonzero Q16 peak is shifted by eight to make units of 2^-24.
        lead = 6'd8;
        for (integer position = 1; position < 32; position++) begin
            if (peak[position]) lead = 6'(position + 8);
        end
        shift_threshold = {33'b0, qmax} << approximate;
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            qmax <= 0;
            qmax_log <= 0;
            peak <= 0;
            approximate <= 0;
            spacing <= 0;
            divisor <= 0;
            remainder <= 0;
            trial <= 0;
            quotient <= 0;
            mantissa <= 0;
            steps <= 0;
            scale_fp16 <= 0;
            scale_q24 <= 0;
            format_error <= 0;
        end else begin
            case (phase)
                IDLE: if (peak_valid) begin
                    peak <= peak_q16;
                    scale_fp16 <= 0;
                    scale_q24 <= 0;
                    format_error <= bits != 5 && bits != 6 && bits != 8;
                    case (bits)
                        5: begin qmax <= 7'd15; qmax_log <= 3'd3; end
                        6: begin qmax <= 7'd31; qmax_log <= 3'd4; end
                        default: begin qmax <= 7'd127; qmax_log <= 3'd6; end
                    endcase
                    phase <= peak_q16 == 0 || (bits != 5 && bits != 6 && bits != 8) ? SEND : FIND_EXPONENT;
                end
                FIND_EXPONENT: begin
                    approximate <= lead - {3'b0, qmax_log};
                    phase <= CHOOSE_SPACING;
                end
                CHOOSE_SPACING: begin
                    spacing <= actual <= 10 ? 6'd0 : actual - 6'd10;
                    phase <= START_DIVIDE;
                end
                START_DIVIDE: begin
                    divisor <= shifted_divisor;
                    trial <= {shifted_divisor, 10'b0};
                    remainder <= {peak, 8'b0};
                    steps <= 4'd11;
                    quotient <= 0;
                    phase <= DIVIDE;
                end
                DIVIDE: begin
                    // The spacing selected above limits the unrounded mantissa to 11 bits.
                    if (take_trial) remainder <= {next_high, difference_low[19:0]};
                    quotient <= {quotient[9:0], take_trial};
                    trial <= trial >> 1;
                    steps <= steps - 1'b1;
                    if (steps == 1) phase <= ROUND;
                end
                ROUND: begin
                    mantissa <= {1'b0, quotient} + {11'b0, round_up};
                    phase <= ENCODE;
                end
                ENCODE: begin
                    scale_q24 <= {28'b0, mantissa} << spacing;
                    if (spacing == 0 && mantissa < 1024) begin
                        scale_fp16 <= {6'b0, mantissa[9:0]};
                    end else if (mantissa == 2048) begin
                        scale_fp16 <= {1'b0, (spacing[4:0] + 5'd2), 10'b0};
                    end else begin
                        scale_fp16 <= {1'b0, (spacing[4:0] + 5'd1), mantissa[9:0]};
                    end
                    phase <= SEND;
                end
                SEND: if (scale_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
