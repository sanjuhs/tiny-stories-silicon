module w8_activation_interp (
    input  logic clk,
    input  logic reset,
    input  logic input_valid,
    output logic input_ready,
    input  logic [1:0] operation,
    input  logic signed [31:0] input_q16,
    output logic table_req_valid,
    input  logic table_req_ready,
    output logic [9:0] table_word_address,
    input  logic table_resp_valid,
    output logic table_resp_ready,
    input  logic signed [31:0] table_word_q16,
    output logic result_valid,
    input  logic result_ready,
    output logic signed [31:0] result_q16
);
    typedef enum logic [2:0] {IDLE, REQ_LEFT, WAIT_LEFT, REQ_RIGHT, WAIT_RIGHT,
                              SCALE_DIFF, ROUND_RESULT, SEND} phase_t;
    phase_t phase;

    logic [9:0] table_base, left_address;
    logic signed [31:0] lower, upper, clamped;
    logic [8:0] final_index, left_index;
    logic [20:0] offset;
    logic [12:0] fraction;
    logic signed [31:0] left_word;
    logic signed [12:0] difference;
    logic signed [26:0] product, adjusted;
    logic signed [31:0] rounded_delta;

    always_comb begin
        lower = -32'sd524288;
        upper = 32'sd524288;
        final_index = 9'd256;
        case (operation)
            2'd0: table_base = 10'd0;
            2'd1: table_base = 10'd257;
            2'd2: table_base = 10'd514;
            default: begin
                table_base = 10'd771;
                lower = -32'sd786432;
                upper = 0;
                final_index = 9'd192;
            end
        endcase
        clamped = input_q16 < lower ? lower : input_q16 > upper ? upper : input_q16;
        offset = 21'(clamped - lower);
        left_index = offset[20:12] == final_index ? final_index - 1'b1 : offset[20:12];
    end

    assign input_ready = phase == IDLE;
    assign table_req_valid = phase == REQ_LEFT || phase == REQ_RIGHT;
    assign table_resp_ready = phase == WAIT_LEFT || phase == WAIT_RIGHT;
    assign table_word_address = left_address + (phase == REQ_RIGHT ? 10'd1 : 10'd0);
    assign result_valid = phase == SEND;
    assign adjusted = product + 27'sd2048;
    assign rounded_delta = 32'(adjusted) >>> 12;

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            left_address <= 0;
            fraction <= 0;
            left_word <= 0;
            difference <= 0;
            product <= 0;
            result_q16 <= 0;
        end else begin
            case (phase)
                IDLE: if (input_valid) begin
                    if (operation == 2'd2 && (input_q16 < lower || input_q16 > upper)) begin
                        result_q16 <= input_q16 < lower ? 32'sd0 : input_q16;
                        phase <= SEND;
                    end else begin
                        left_address <= table_base + {1'b0, left_index};
                        fraction <= offset[20:12] == final_index ? 13'd4096 : {1'b0, offset[11:0]};
                        phase <= REQ_LEFT;
                    end
                end
                REQ_LEFT: if (table_req_ready)
                    phase <= WAIT_LEFT;
                WAIT_LEFT: if (table_resp_valid) begin
                    left_word <= table_word_q16;
                    phase <= REQ_RIGHT;
                end
                REQ_RIGHT: if (table_req_ready)
                    phase <= WAIT_RIGHT;
                WAIT_RIGHT: if (table_resp_valid) begin
                    // The programmed activation tables guarantee signed 13-bit adjacent differences.
                    difference <= 13'(table_word_q16 - left_word);
                    phase <= SCALE_DIFF;
                end
                SCALE_DIFF: begin
                    product <= difference * $signed({1'b0, fraction});
                    phase <= ROUND_RESULT;
                end
                ROUND_RESULT: begin
                    result_q16 <= left_word + rounded_delta;
                    phase <= SEND;
                end
                SEND: if (result_ready)
                    phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
