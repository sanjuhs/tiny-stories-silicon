// Read one attention descriptor from the frozen raw99 directory.
// Matrices are R, K, V, O, W1, W2, A1, A2, V1, V2, G1 and G2.
module w14_attention_matrix_descriptor (
    input  logic clk, reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic [2:0] block_index,
    input  logic [3:0] matrix_index,
    output logic done_valid, done_error,
    input  logic done_ready,
    output logic [2:0] shape,
    output logic huffman,
    output logic [20:0] payload, scales, lengths, offsets, size,
    output logic rom_req_valid,
    input  logic rom_req_ready,
    output logic [20:0] rom_address,
    input  logic rom_byte_valid,
    output logic rom_byte_ready,
    input  logic [7:0] rom_byte,
    input  logic rom_byte_error
);
    typedef enum logic [2:0] {IDLE, READ, RECEIVE, CHECK, DONE} phase_t;
    phase_t phase;
    logic [6:0] descriptor_index;
    logic [4:0] position;
    logic [7:0][31:0] entry;
    wire [6:0] block_offset = (7'(block_index) << 4) - (7'(block_index) << 1);
    wire [6:0] matrix_offset = 7'(matrix_index) + (matrix_index >= 4 ? 7'd2 : 7'd0);
    wire [31:0] kind = entry[0];
    wire [31:0] dimensions = entry[1];
    wire [8:0] columns = dimensions[24:16];
    wire [8:0] rows = dimensions[8:0];
    wire invalid_command = block_index >= 6 || matrix_index >= 12;

    function automatic logic bulk_span(input logic [31:0] address, bytes);
        return bytes != 0 && address >= 32'd284328 &&
               {1'b0, address} + {1'b0, bytes} <= 33'd1544596;
    endfunction

    always_comb begin
        case ({rows, columns})
            {9'd256, 9'd256}: shape = 1;
            {9'd32, 9'd256}: shape = 2;
            {9'd64, 9'd256}: shape = 3;
            {9'd256, 9'd32}: shape = 4;
            {9'd256, 9'd64}: shape = 5;
            default: shape = 0;
        endcase
    end

    assign start_ready = !reset && phase == IDLE;
    assign done_valid = !reset && phase == DONE;
    assign rom_req_valid = !reset && phase == READ;
    assign rom_byte_ready = !reset && phase == RECEIVE;
    assign rom_address = 21'd1531084 + {9'b0, descriptor_index, position};
    assign payload = entry[2][20:0];
    assign size = entry[3][20:0];
    assign scales = entry[4][20:0];
    assign offsets = entry[6][20:0];
    assign lengths = entry[7][20:0];
    assign huffman = kind == 3;
    wire invalid_descriptor = (kind != 3 && kind != 4) || shape == 0 || |dimensions[31:25] || |dimensions[15:9] ||
                              !bulk_span(entry[2], entry[3]) ||
                              !bulk_span(entry[4], entry[5]) || entry[5] != (32'(rows) << 1) ||
                              (huffman && (!bulk_span(entry[7], 32'd8) ||
                                           !bulk_span(entry[6], 32'(rows) * 3)));

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            done_error <= 0;
        end else begin
            case (phase)
                IDLE: if (start_valid) begin
                    descriptor_index <= 7'd6 + block_offset + matrix_offset;
                    position <= 0;
                    done_error <= invalid_command;
                    phase <= invalid_command ? DONE : READ;
                end
                READ: if (rom_req_ready) phase <= RECEIVE;
                RECEIVE: if (rom_byte_valid) begin
                    entry[position[4:2]][{position[1:0], 3'b000} +: 8] <= rom_byte;
                    position <= position + 1'b1;
                    if (rom_byte_error) begin
                        done_error <= 1;
                        phase <= DONE;
                    end else phase <= (&position) ? CHECK : READ;
                end
                CHECK: begin
                    done_error <= invalid_descriptor;
                    phase <= DONE;
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
