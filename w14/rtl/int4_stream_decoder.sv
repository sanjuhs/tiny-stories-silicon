module int4_stream_decoder (
    input  logic         clk,
    input  logic         reset,
    input  logic         start_row,
    input  logic         raw_mode,
    input  logic [15:0]  row_symbols,
    input  logic [239:0] prefix_mask,
    input  logic [239:0] prefix_code,
    input  logic [63:0]  prefix_length,
    input  logic         byte_valid,
    output logic         byte_ready,
    input  logic [7:0]   byte_data,
    output logic         symbol_valid,
    input  logic         symbol_ready,
    output logic [3:0]   symbol,
    output logic         row_done,
    output logic         trailing_byte
);
    logic [22:0] buffer_bits;
    logic [4:0] buffer_count;
    logic [15:0] remaining_symbols;
    logic [3:0] length;
    logic take_byte, take_symbol;
    logic [4:0] remaining_bits;
    logic [22:0] remaining_buffer;

    always_comb begin
        symbol = 0;
        length = 0;
        for (int i = 0; i < 16; i++) begin
            if (prefix_length[4*i +: 4] != 0 &&
                (buffer_bits[22:8] & prefix_mask[15*i +: 15]) == prefix_code[15*i +: 15]) begin
                // The configured codes are prefix-free, so at most one matches.
                symbol = symbol | 4'(i);
                length = length | prefix_length[4*i +: 4];
            end
        end
        if (raw_mode) begin
            symbol = buffer_bits[22:19];
            length = 4;
        end
    end

    assign symbol_valid = remaining_symbols != 0 && length != 0 && buffer_count >= {1'b0, length};
    assign trailing_byte = buffer_count >= 8;
    assign take_symbol = symbol_valid && symbol_ready;
    assign remaining_bits = take_symbol ? buffer_count - {1'b0, length} : buffer_count;
    assign remaining_buffer = take_symbol ? buffer_bits << length : buffer_bits;
    assign byte_ready = remaining_symbols != 0 && remaining_bits <= 15 &&
                        !(take_symbol && remaining_symbols == 1);
    assign take_byte = byte_valid && byte_ready;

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
            buffer_count <= remaining_bits + (take_byte ? 5'd8 : 5'd0);
            buffer_bits <= remaining_buffer |
                           (take_byte ? ({byte_data, 15'b0} >> remaining_bits) : 23'd0);
            if (take_symbol)
                remaining_symbols <= remaining_symbols - 1'b1;
            row_done <= take_symbol && remaining_symbols == 1;
        end
    end
endmodule
