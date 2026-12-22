// Preserve the canonical unpadded byte stride. Each raw row starts on the
// containing x32 word and ends on the word containing its last packed byte.
module w14_x32_ternary_rows #(
    parameter int BUFFER_BYTES = 12,
    parameter bit REGISTERED_WORD_READY = 0,
    localparam int BUFFER_BITS = 8 * BUFFER_BYTES
) (
    input  logic clk, reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic [10:0] columns,
    input  logic [8:0] packed_bytes,
    input  logic [7:0][1:0] first_skip,
    input  logic [7:0] raw_valid,
    output logic [7:0] raw_ready,
    input  logic [7:0][31:0] raw_word,
    input  logic act_valid,
    output logic act_ready,
    input  logic [15:0][7:0] activation,
    output logic done_valid,
    input  logic done_ready,
    output logic done_error,
    output logic [7:0][31:0] dot
);
    logic [7:0] aligned_valid, aligned_ready;
    logic [7:0][31:0] aligned_word;
    if (BUFFER_BYTES != 8 && BUFFER_BYTES != 12)
        initial $fatal(1, "The row assembly buffer supports two or three physical words");
    w8_x32_ternary_tile #(.MOST_SIGNIFICANT_TRIT_FIRST(1), .REGISTERED_WORD_READY(REGISTERED_WORD_READY)) tile (
        .clk, .reset, .start_valid, .start_ready, .columns,
        .word_valid(aligned_valid), .word_ready(aligned_ready), .word_data(aligned_word),
        .act_valid, .act_ready, .activation, .done_valid, .done_ready, .done_error, .dot
    );

    for (genvar row = 0; row < 8; ++row) begin : align_row
        logic [BUFFER_BITS-1:0] buffer;
        logic [3:0] count;
        logic [8:0] remaining;
        logic [1:0] skip;
        wire push = raw_valid[row] && raw_ready[row];
        wire pop = aligned_valid[row] && aligned_ready[row];
        wire [2:0] available = 3'd4 - {1'b0, skip};
        wire [2:0] accepted = remaining < 9'(available) ? remaining[2:0] : available;
        wire [3:0] retained = pop ? (count < 4 ? 4'd0 : count - 4'd4) : count;
        wire [BUFFER_BITS-1:0] unconsumed = pop ? buffer >> 32 : buffer;
        wire [31:0] unskipped = raw_word[row] >> {skip, 3'b000};
        wire [31:0] payload;
        // With an unaligned start, a steady stream may carry seven bytes.
        // A third word leaves room for the next raw word based only on the
        // registered count, keeping activation readiness off this port.
        assign raw_ready[row] = !reset && remaining != 0 && count <= 4'(BUFFER_BYTES - 4);
        assign aligned_valid[row] = !reset && (count >= 4 || (remaining == 0 && count != 0));

        for (genvar index = 0; index < 4; ++index) begin : row_byte
            assign payload[index*8 +: 8] = index < 32'(accepted) ? unskipped[index*8 +: 8] : 8'd0;
            // Five base-three digits of one denote five zero weights.
            assign aligned_word[row][index*8 +: 8] = index < 32'(count) ? buffer[index*8 +: 8] : 8'd121;
        end

        always_ff @(posedge clk) begin
            if (reset) begin
                buffer <= '0;
                count <= 0;
                remaining <= 0;
                skip <= 0;
            end else if (start_valid && start_ready) begin
                buffer <= '0;
                count <= 0;
                remaining <= packed_bytes;
                skip <= first_skip[row];
            end else begin
                if (push || pop) begin
                    buffer <= unconsumed | (push ? (BUFFER_BITS'(payload) << {retained, 3'b000}) : '0);
                    count <= retained + (push ? {1'b0, accepted} : 4'd0);
                end
                if (push) begin
                    remaining <= remaining - 9'(accepted);
                    skip <= 0;
                end
            end
        end
    end
endmodule
