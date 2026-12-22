// Load one W8 six-bit head from the persistent SRAM area into a row-major Q16 tile.
module w8_head_state_load #(
    parameter int SRAM_BANKS = 14,
    parameter bit SUPPORT_Q5 = 0,
    localparam int ADDR_BITS = 10 + $clog2(SRAM_BANKS)
) (
    input  logic clk,
    input  logic reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic q5_state,
    input  logic [ADDR_BITS-1:0] scratch_base,
    input  logic [ADDR_BITS-1:0] state_base,
    output logic done_valid,
    input  logic done_ready,
    output logic done_error,
    output logic done_saturated,
    output logic mem_req_valid,
    input  logic mem_req_ready,
    output logic [ADDR_BITS-1:0] mem_addr,
    output logic mem_write,
    output logic [31:0] mem_write_data,
    input  logic mem_resp_valid,
    output logic mem_resp_ready,
    input  logic mem_resp_error,
    input  logic [31:0] mem_read_data
);
    typedef enum logic [3:0] {IDLE, READ_SCALE, GET_SCALE, READ_CODES, GET_CODES, SELECT_CODE, MULTIPLY,
                              ROUND_Q16, WRITE_TILE, GET_ACK, DONE} phase_t;
    phase_t phase;
    logic [ADDR_BITS-1:0] scratch, state_in;
    logic [3:0] row, column;
    logic [1:0] word_number;
    logic [95:0] codes;
    logic [39:0] active_scale, odd_scale;
    logic [5:0] magnitude;
    logic [45:0] product;
    logic negative;
    logic q5;
    logic [31:0] output_q16;

    wire [7:0] q5_offset = 8'(row) + 8'({row, 2'b0}) + (column[0] ? 8'd16 : 8'd0);
    wire [4:0] q5_code = codes[7'(q5_offset) +: 5];
    wire [5:0] code = SUPPORT_Q5 && q5 ? {q5_code[4], q5_code} : codes[6*row +: 6];
    wire [5:0] code_magnitude = code[5] ? ~code + 1'b1 : code;
    wire [7:0] fraction = product[7:0];
    wire round_up = fraction > 8'd128 || (fraction == 8'd128 && product[8]);
    wire [38:0] rounded = {1'b0, product[45:8]} + {38'b0, round_up};
    wire [38:0] limit = negative ? 39'd2147483648 : 39'd2147483647;
    localparam int SRAM_WORDS = SRAM_BANKS * 1024;
    wire [ADDR_BITS:0] state_words = SUPPORT_Q5 && q5_state ? (ADDR_BITS+1)'(48) : (ADDR_BITS+1)'(56);
    wire [ADDR_BITS-1:0] pair_offset = ADDR_BITS'({column[3:1], 2'b0}) + ADDR_BITS'({column[3:1], 1'b0});
    wire overlapping = ({1'b0, scratch_base} < {1'b0, state_base} + state_words) &&
                       ({1'b0, state_base} < {1'b0, scratch_base} + (ADDR_BITS+1)'(256));
    wire invalid_span = scratch_base > ADDR_BITS'(SRAM_WORDS - 256) ||
                        {1'b0, state_base} + state_words > (ADDR_BITS+1)'(SRAM_WORDS) || overlapping;

    function automatic logic [39:0] fp16_to_q24(input logic [15:0] bits);
        if (bits[14:10] == 0)
            fp16_to_q24 = {30'b0, bits[9:0]};
        else
            fp16_to_q24 = {29'b0, 1'b1, bits[9:0]} << (bits[14:10] - 1'b1);
    endfunction

    function automatic logic invalid_fp16(input logic [15:0] bits);
        invalid_fp16 = bits[14:10] == 31 || (bits[15] && bits[14:0] != 0);
    endfunction

    assign start_ready = !reset && phase == IDLE;
    assign done_valid = !reset && phase == DONE;
    assign mem_req_valid = !reset && (phase == READ_SCALE || phase == READ_CODES || phase == WRITE_TILE);
    assign mem_resp_ready = !reset && (phase == GET_SCALE || phase == GET_CODES || phase == GET_ACK);
    assign mem_write = phase == WRITE_TILE;
    assign mem_write_data = output_q16;

    always_comb begin
        case (phase)
            READ_SCALE: mem_addr = state_in + (SUPPORT_Q5 && q5 ? pair_offset + ADDR_BITS'(5) :
                                               ADDR_BITS'(48) + ADDR_BITS'(column[3:1]));
            READ_CODES: mem_addr = SUPPORT_Q5 && q5 ? state_in + pair_offset +
                         (column[0] ? ADDR_BITS'(2) : 0) + ADDR_BITS'(word_number) :
                         state_in + ADDR_BITS'(column) + ADDR_BITS'({column, 1'b0}) + ADDR_BITS'(word_number);
            WRITE_TILE: mem_addr = scratch + ADDR_BITS'({row, column});
            default: mem_addr = 0;
        endcase
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            scratch <= 0;
            state_in <= 0;
            row <= 0;
            column <= 0;
            word_number <= 0;
            codes <= 0;
            active_scale <= 0;
            odd_scale <= 0;
            magnitude <= 0;
            product <= 0;
            negative <= 0;
            q5 <= 0;
            output_q16 <= 0;
            done_error <= 0;
            done_saturated <= 0;
        end else begin
            case (phase)
                IDLE: if (start_valid) begin
                    scratch <= scratch_base;
                    state_in <= state_base;
                    q5 <= SUPPORT_Q5 && q5_state;
                    row <= 0;
                    column <= 0;
                    word_number <= 0;
                    done_error <= invalid_span;
                    done_saturated <= 0;
                    phase <= invalid_span ? DONE : READ_SCALE;
                end
                READ_SCALE: if (mem_req_ready) phase <= GET_SCALE;
                GET_SCALE: if (mem_resp_valid) begin
                    if (mem_resp_error || invalid_fp16(mem_read_data[15:0]) || invalid_fp16(mem_read_data[31:16])) begin
                        done_error <= 1;
                        phase <= DONE;
                    end else begin
                        active_scale <= fp16_to_q24(mem_read_data[15:0]);
                        odd_scale <= fp16_to_q24(mem_read_data[31:16]);
                        phase <= READ_CODES;
                    end
                end
                READ_CODES: if (mem_req_ready) phase <= GET_CODES;
                GET_CODES: if (mem_resp_valid) begin
                    if (mem_resp_error) begin
                        done_error <= 1;
                        phase <= DONE;
                    end else begin
                        codes[32*word_number +: 32] <= mem_read_data;
                        word_number <= word_number + 1'b1;
                        phase <= word_number == 2 ? SELECT_CODE : READ_CODES;
                    end
                end
                SELECT_CODE: begin
                    negative <= code[5];
                    magnitude <= code_magnitude;
                    phase <= MULTIPLY;
                end
                MULTIPLY: begin
                    product <= magnitude * active_scale;
                    phase <= ROUND_Q16;
                end
                ROUND_Q16: begin
                    if (rounded > limit) begin
                        output_q16 <= negative ? 32'h80000000 : 32'h7fffffff;
                        done_saturated <= 1;
                    end else begin
                        output_q16 <= negative ? ~rounded[31:0] + 1'b1 : rounded[31:0];
                    end
                    phase <= WRITE_TILE;
                end
                WRITE_TILE: if (mem_req_ready) phase <= GET_ACK;
                GET_ACK: if (mem_resp_valid) begin
                    if (mem_resp_error) begin
                        done_error <= 1;
                        phase <= DONE;
                    end else if (row != 15) begin
                        row <= row + 1'b1;
                        phase <= SELECT_CODE;
                    end else if (column == 15) begin
                        phase <= DONE;
                    end else begin
                        row <= 0;
                        column <= column + 1'b1;
                        word_number <= 0;
                        if (!column[0]) active_scale <= odd_scale;
                        phase <= column[0] ? READ_SCALE : READ_CODES;
                    end
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
