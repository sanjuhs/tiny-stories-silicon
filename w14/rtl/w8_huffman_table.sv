// Expand the 16 length nibbles in packed ROM into the decoder's canonical prefixes.
module w8_huffman_table (
    input  logic clk,
    input  logic reset,
    input  logic req_valid,
    output logic req_ready,
    input  logic [63:0] lengths,
    output logic table_valid,
    input  logic table_ready,
    output logic table_error,
    output logic [239:0] prefix_mask,
    output logic [239:0] prefix_code,
    output logic [63:0] prefix_length
);
    typedef enum logic [2:0] {IDLE, COUNT_LENGTHS, START_CODES, ASSIGN_SYMBOLS, DONE} phase_t;
    phase_t phase;
    logic [4:0] counts [16];
    logic [15:0] codes [16];
    logic [3:0] symbol, length;
    logic [16:0] current_base;

    wire [3:0] symbol_length = prefix_length[4*symbol +: 4];
    wire [3:0] shift = 4'd15 - symbol_length;
    wire [16:0] code_end = current_base + {12'b0, counts[length]};
    wire [16:0] capacity = 17'd1 << length;

    assign req_ready = !reset && phase == IDLE;
    assign table_valid = !reset && phase == DONE;

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            symbol <= 0;
            length <= 1;
            current_base <= 0;
            table_error <= 0;
            prefix_length <= 0;
            prefix_mask <= 0;
            prefix_code <= 0;
        end else begin
            case (phase)
                IDLE: if (req_valid) begin
                    prefix_length <= lengths;
                    prefix_mask <= 0;
                    prefix_code <= 0;
                    symbol <= 0;
                    length <= 1;
                    current_base <= 0;
                    table_error <= lengths == 0;
                    for (integer index = 0; index < 16; ++index) counts[index] <= 0;
                    phase <= lengths == 0 ? DONE : COUNT_LENGTHS;
                end
                COUNT_LENGTHS: begin
                    if (symbol_length != 0) counts[symbol_length] <= counts[symbol_length] + 1'b1;
                    symbol <= symbol + 1'b1;
                    if (symbol == 15) phase <= START_CODES;
                end
                START_CODES: begin
                    if (code_end > capacity) begin
                        table_error <= 1;
                        phase <= DONE;
                    end else begin
                        codes[length] <= current_base[15:0];
                        current_base <= code_end << 1;
                        length <= length + 1'b1;
                        if (length == 15) phase <= ASSIGN_SYMBOLS;
                    end
                end
                ASSIGN_SYMBOLS: begin
                    if (symbol_length != 0) begin
                        prefix_mask[15*symbol +: 15] <= 15'h7fff << shift;
                        prefix_code[15*symbol +: 15] <= codes[symbol_length][14:0] << shift;
                        codes[symbol_length] <= codes[symbol_length] + 1'b1;
                    end
                    symbol <= symbol + 1'b1;
                    if (symbol == 15) phase <= DONE;
                end
                DONE: if (table_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
