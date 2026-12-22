// Stream a contiguous slice of signed INT8 parameters sharing one FP16 scale.
module w8_packed_vector_reader (
    input  logic clk,
    input  logic reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic [17:0] scale_base,
    input  logic [17:0] value_base,
    input  logic [10:0] first_index,
    input  logic [10:0] value_count,
    input  logic [10:0] table_size,
    output logic result_valid,
    input  logic result_ready,
    output logic [10:0] result_index,
    output logic signed [31:0] result_q16,
    output logic done_valid,
    input  logic done_ready,
    output logic done_error,
    output logic rom_valid,
    input  logic rom_ready,
    output logic [17:0] rom_address,
    input  logic rom_byte_valid,
    output logic rom_byte_ready,
    input  logic [7:0] rom_byte,
    input  logic rom_error
);
    typedef enum logic [3:0] {IDLE, READ_SCALE, SCALE_RESPONSE, CHECK_SCALE, READ_VALUE, VALUE_RESPONSE,
                              MULTIPLY, ROUND_VALUE, EMIT, DONE} phase_t;
    phase_t phase;
    logic [17:0] address, next_value;
    logic [10:0] remaining;
    logic upper;
    logic [15:0] scale_fp16;
    logic [23:0] scale_q24;
    logic scale_error;
    logic signed [7:0] raw;
    logic signed [32:0] product;
    wire [11:0] end_index = {1'b0, first_index} + {1'b0, value_count};
    wire [18:0] end_address = {1'b0, value_base} + {8'b0, table_size};
    wire bad_range = value_count == 0 || end_index > {1'b0, table_size} ||
                     scale_base == 18'h3ffff || end_address > 19'd262144;
    wire round_up = product[7:0] > 128 || (product[7:0] == 128 && product[8]);
    wire signed [31:0] quotient = {{7{product[32]}}, product[32:8]};

    assign start_ready = !reset && phase == IDLE;
    assign result_valid = !reset && phase == EMIT;
    assign done_valid = !reset && phase == DONE;
    assign rom_valid = !reset && (phase == READ_SCALE || phase == READ_VALUE);
    assign rom_byte_ready = !reset && (phase == SCALE_RESPONSE || phase == VALUE_RESPONSE);
    assign rom_address = phase == READ_SCALE || phase == SCALE_RESPONSE ? address : next_value;

    w8_weight_scale_q24 decode (
        .fp32(1'b0), .ieee_bits({16'b0, scale_fp16}), .scale_q24, .range_error(scale_error)
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            address <= 0;
            next_value <= 0;
            remaining <= 0;
            result_index <= 0;
            result_q16 <= 0;
            done_error <= 0;
            upper <= 0;
            scale_fp16 <= 0;
            raw <= 0;
            product <= 0;
        end else if (rom_byte_valid && rom_byte_ready && rom_error) begin
            done_error <= 1;
            phase <= DONE;
        end else begin
            case (phase)
                IDLE: if (start_valid) begin
                    address <= scale_base;
                    next_value <= value_base + {7'b0, first_index};
                    result_index <= first_index;
                    remaining <= value_count;
                    upper <= 0;
                    done_error <= bad_range;
                    phase <= bad_range ? DONE : READ_SCALE;
                end
                READ_SCALE: if (rom_ready) phase <= SCALE_RESPONSE;
                SCALE_RESPONSE: if (rom_byte_valid) begin
                    if (upper) scale_fp16[15:8] <= rom_byte;
                    else scale_fp16[7:0] <= rom_byte;
                    upper <= 1;
                    address <= address + 1'b1;
                    phase <= upper ? CHECK_SCALE : READ_SCALE;
                end
                CHECK_SCALE: begin
                    done_error <= scale_error;
                    phase <= scale_error ? DONE : READ_VALUE;
                end
                READ_VALUE: if (rom_ready) phase <= VALUE_RESPONSE;
                VALUE_RESPONSE: if (rom_byte_valid) begin
                    raw <= rom_byte;
                    next_value <= next_value + 1'b1;
                    phase <= MULTIPLY;
                end
                MULTIPLY: begin
                    product <= raw * $signed({1'b0, scale_q24});
                    phase <= ROUND_VALUE;
                end
                ROUND_VALUE: begin
                    result_q16 <= quotient + $signed({31'b0, round_up});
                    phase <= EMIT;
                end
                EMIT: if (result_ready) begin
                    result_index <= result_index + 1'b1;
                    remaining <= remaining - 1'b1;
                    phase <= remaining == 1 ? DONE : READ_VALUE;
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
