// Retire two consecutive symbols with canonical code lengths of at most eight.
module w14_huffman_pair_decoder (
    input  logic clk, reset, start_row,
    input  logic [15:0] row_symbols,
    input  logic [239:0] prefix_mask, prefix_code,
    input  logic [63:0] prefix_length,
    input  logic byte_valid,
    output logic byte_ready,
    input  logic [7:0] byte_data,
    output logic symbol_valid,
    input  logic symbol_ready,
    output logic [3:0] symbol, next_symbol,
    output logic row_done,
    output logic trailing_byte
);
    logic [31:0] buffer_bits;
    logic [5:0] buffer_count;
    logic [15:0] remaining_symbols;
    logic [3:0] first_length, second_length;
    logic [31:0] after_first;
    logic [5:0] remaining_bits;
    logic [31:0] remaining_buffer;
    wire [4:0] pair_length = {1'b0, first_length} + {1'b0, second_length};

    function automatic logic [7:0] match_prefix(input logic [7:0] bits);
        logic [7:0] match_value;
        match_value = '0;
        for (int index = 0; index < 16; ++index)
            if (prefix_length[4*index +: 4] != 0 &&
                (bits & prefix_mask[15*index+7 +: 8]) == prefix_code[15*index+7 +: 8]) begin
                match_value |= {prefix_length[4*index +: 4], 4'(index)};
            end
        return match_value;
    endfunction

    always_comb begin
        {first_length, symbol} = match_prefix(buffer_bits[31:24]);
        after_first = buffer_bits << first_length;
        {second_length, next_symbol} = match_prefix(after_first[31:24]);
    end

    assign symbol_valid = remaining_symbols != 0 && first_length != 0 &&
                          second_length != 0 && buffer_count >= {1'b0, pair_length};
    assign trailing_byte = buffer_count >= 8;
    wire take_pair = symbol_valid && symbol_ready;
    assign remaining_bits = take_pair ? buffer_count - {1'b0, pair_length} : buffer_count;
    assign remaining_buffer = take_pair ? after_first << second_length : buffer_bits;
    assign byte_ready = remaining_symbols != 0 && remaining_bits <= 24 &&
                        !(take_pair && remaining_symbols == 2);
    wire take_byte = byte_valid && byte_ready;

    always_ff @(posedge clk) begin
        if (reset) begin
            buffer_count <= 0;
            buffer_bits <= 0;
            remaining_symbols <= 0;
            row_done <= 0;
        end else if (start_row) begin
            buffer_count <= 0;
            buffer_bits <= 0;
            remaining_symbols <= row_symbols;
            row_done <= 0;
        end else begin
            buffer_count <= remaining_bits + (take_byte ? 6'd8 : 6'd0);
            buffer_bits <= remaining_buffer |
                           (take_byte ? ({byte_data, 24'b0} >> remaining_bits) : 32'd0);
            if (take_pair)
                remaining_symbols <= remaining_symbols - 2;
            row_done <= take_pair && remaining_symbols == 2;
        end
    end
endmodule
