// Six FFN descriptor offsets in bytes, checked against the W14 layout.
module w14_frozen_ffn_map (
    input logic [2:0] block_index,
    output logic valid, key_huffman,
    output logic [20:0] key_payload_byte, key_scales_byte, value_payload_byte, value_scales_byte,
    output logic [20:0] key_lengths_byte, key_offsets_byte, key_payload_bytes
);
    logic [146:0] locations;
    assign valid = block_index < 6;
    assign key_huffman = block_index == 5;
    assign {key_payload_byte, key_scales_byte, value_payload_byte, value_scales_byte,
            key_lengths_byte, key_offsets_byte, key_payload_bytes} = locations;
    always_comb begin
        case (block_index)
            3'd0: locations = {21'd355022, 21'd404942, 21'd406862, 21'd456014, 21'd0, 21'd0, 21'd0};
            3'd1: locations = {21'd530678, 21'd580598, 21'd582518, 21'd631670, 21'd0, 21'd0, 21'd0};
            3'd2: locations = {21'd721430, 21'd771350, 21'd773270, 21'd822422, 21'd0, 21'd0, 21'd0};
            3'd3: locations = {21'd912374, 21'd962294, 21'd964214, 21'd1013366, 21'd0, 21'd0, 21'd0};
            3'd4: locations = {21'd1102757, 21'd1152677, 21'd1154597, 21'd1203749, 21'd0, 21'd0, 21'd0};
            3'd5: locations = {21'd1300897, 21'd1403109, 21'd1405029, 21'd1454181, 21'd1300889, 21'd1298009, 21'd102212};
            default: locations = '0;
        endcase
    end
endmodule
