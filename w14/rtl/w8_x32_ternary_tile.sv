// Eight row streams share sixteen signed INT8 activations per issue.
// Four little-endian bytes supply 20 ternary digits per row. Each row is padded to a word.
module w8_x32_ternary_tile #(
    parameter bit MOST_SIGNIFICANT_TRIT_FIRST = 0,
    parameter bit REGISTERED_WORD_READY = 0,
    localparam int QUEUE_CHUNKS = REGISTERED_WORD_READY ? 15 : 10,
    localparam int QUEUE_BITS = 8 * QUEUE_CHUNKS
) (
    input  logic clk,
    input  logic reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic [10:0] columns,
    input  logic [7:0] word_valid,
    output logic [7:0] word_ready,
    input  logic [7:0][31:0] word_data,
    input  logic act_valid,
    output logic act_ready,
    input  logic [15:0][7:0] activation,
    output logic done_valid,
    input  logic done_ready,
    output logic done_error,
    output logic [7:0][31:0] dot
);
    typedef enum logic [1:0] {IDLE, RUN, DONE} phase_t;
    phase_t phase;
    logic [10:0] remaining;
    logic empty_command;
    logic [7:0] row_ready, row_error;
    wire [4:0] terms = remaining > 16 ? 5'd16 : remaining[4:0];
    wire issue = act_valid && act_ready;
    wire last = remaining <= 16;

    assign start_ready = !reset && phase == IDLE;
    assign act_ready = !reset && phase == RUN && (&row_ready);
    assign done_valid = !reset && phase == DONE;
    assign done_error = empty_command || (|row_error);

    for (genvar row = 0; row < 8; ++row) begin : row_stream
        logic [QUEUE_BITS-1:0] queue;
        logic [3:0] used_chunks;
        logic [10:0] unfetched;
        logic signed [18:0] accumulated;
        wire [3:0] retained = issue ? (last ? 4'd0 : used_chunks - 4'd4) : used_chunks;
        wire [QUEUE_BITS-1:0] shifted = issue ? queue >> 32 : queue;
        wire [3:0] ready_chunks = REGISTERED_WORD_READY ? used_chunks : retained;
        wire push = word_valid[row] && word_ready[row];
        wire [39:0] decoded;
        wire [3:0] invalid_code;
        wire signed [8:0] signed_terms [0:15];
        wire signed [9:0] sums_of_two [0:7];
        wire signed [10:0] sums_of_four [0:3];
        wire signed [11:0] sums_of_eight [0:1];
        wire signed [12:0] partial = $signed({sums_of_eight[0][11], sums_of_eight[0]}) +
                                     $signed({sums_of_eight[1][11], sums_of_eight[1]});

        // The larger queue reserves a complete incoming word based on local
        // registered occupancy, independent of the eight-row issue decision.
        assign word_ready[row] = !reset && phase == RUN && unfetched != 0 && ready_chunks <= 4'(QUEUE_CHUNKS - 5);
        assign row_ready[row] = {used_chunks, 2'b00} >= {1'b0, terms};
        assign dot[row] = {{13{accumulated[18]}}, accumulated};

        for (genvar byte_index = 0; byte_index < 4; ++byte_index) begin : unpack
            wire [7:0] packed_byte = word_data[row][byte_index*8 +: 8];
            wire [9:0] decoded_byte;
            trit_decode decode (.packed_word(packed_byte), .trits(decoded_byte));
            for (genvar digit = 0; digit < 5; digit++) begin : trit_order
                localparam int INDEX = MOST_SIGNIFICANT_TRIT_FIRST ? 4 - digit : digit;
                assign decoded[byte_index*10 + digit*2 +: 2] = decoded_byte[INDEX*2 +: 2];
            end
            assign invalid_code[byte_index] = unfetched > 11'(byte_index * 5) && packed_byte > 8'd242;
        end
        for (genvar lane = 0; lane < 16; ++lane) begin : signed_term
            wire signed [8:0] operand = {activation[lane][7], activation[lane]};
            wire [1:0] trit = queue[lane*2 +: 2];
            assign signed_terms[lane] = lane >= terms ? 9'sd0 : trit == 2'b11 ? -operand :
                                                            trit == 2'b01 ? operand : 9'sd0;
        end
        for (genvar branch = 0; branch < 8; ++branch) begin : reduce_pairs
            assign sums_of_two[branch] = $signed({signed_terms[2*branch][8], signed_terms[2*branch]}) +
                                         $signed({signed_terms[2*branch+1][8], signed_terms[2*branch+1]});
        end
        for (genvar branch = 0; branch < 4; ++branch) begin : reduce_four
            assign sums_of_four[branch] = $signed({sums_of_two[2*branch][9], sums_of_two[2*branch]}) +
                                          $signed({sums_of_two[2*branch+1][9], sums_of_two[2*branch+1]});
        end
        for (genvar branch = 0; branch < 2; ++branch) begin : reduce_eight
            assign sums_of_eight[branch] = $signed({sums_of_four[2*branch][10], sums_of_four[2*branch]}) +
                                           $signed({sums_of_four[2*branch+1][10], sums_of_four[2*branch+1]});
        end

        always_ff @(posedge clk) begin
            if (reset) begin
                queue <= 0;
                used_chunks <= 0;
                unfetched <= 0;
                accumulated <= 0;
                row_error[row] <= 0;
            end else if (start_valid && start_ready) begin
                queue <= 0;
                used_chunks <= 0;
                unfetched <= columns;
                accumulated <= 0;
                row_error[row] <= 0;
            end else begin
                if (issue || push) begin
                    // Twenty-trit appends and sixteen-trit pops align to four-trit chunks.
                    queue <= shifted | (push ? (QUEUE_BITS'(decoded) << {retained, 3'b000}) : '0);
                    used_chunks <= retained + (push ? 4'd5 : 4'd0);
                end
                if (push) begin
                    unfetched <= unfetched > 20 ? unfetched - 11'd20 : 11'd0;
                    row_error[row] <= row_error[row] || (|invalid_code);
                end
                if (issue) accumulated <= accumulated + {{6{partial[12]}}, partial};
            end
        end
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            remaining <= 0;
            empty_command <= 0;
        end else begin
            case (phase)
                IDLE: if (start_valid) begin
                    remaining <= columns;
                    empty_command <= columns == 0;
                    phase <= columns == 0 ? DONE : RUN;
                end
                RUN: if (issue) begin
                    remaining <= last ? 11'd0 : remaining - 11'd16;
                    if (last) phase <= DONE;
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
