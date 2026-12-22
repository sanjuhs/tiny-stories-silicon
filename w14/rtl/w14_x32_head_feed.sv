// Reads a complete W14 output-rank or vocabulary scan from a shared x32 image.
// Four virtual packets of 64 INT8 bytes each form a rank row. A vocabulary
// packet carries its whole row as 64 bytes of biased INT4 weights.
module w14_x32_head_feed #(
    parameter bit DIRECT_CAPTURE = 0,
    parameter int ROW_SLOTS = 4,
    parameter bit EXTERNAL_FABRIC = 0,
    parameter bit PAIR_VOCABULARY = 0
) (
    input  logic clk, reset,
    input  logic [3:0] address_cycles, release_cycles, read_cycles,
    input  logic rom_allow_start,
    input  logic start_valid, start_rank,
    output logic start_ready, busy, error,
    output logic operand_valid,
    input  logic operand_ready,
    output logic operand_last,
    output logic [11:0] operand_row,
    output logic [3:0] operand_index,
    output logic [15:0][7:0] weight,
    output logic operand_pair,
    output logic [15:0][3:0] weight_extra,
    output logic [23:0] row_scale_q24,
    input  logic [63:0][31:0] bank_dout,
    output logic [63:0][11:0] bank_address,
    output logic [63:0] bank_start, bank_busy, bank_eval, bank_read,
    output logic [63:0] fabric_want,
    output logic [63:0][11:0] fabric_address,
    input  logic [63:0] fabric_start, fabric_resp_valid,
    output logic [63:0] fabric_resp_ready,
    input  logic [63:0][31:0] fabric_resp_word
);
    logic rank;
    logic [12:0] next_command;
    logic [2:0] packet_beat;
    logic scan_ready, cmd_ready, cmd_error, packet_valid, packet_ready, scale_error;
    logic [11:0] packet_row, scale_address;
    logic [511:0] packet_weight;
    logic [31:0] packet_scale, ieee_scale;
    logic [2:0] scale_bank;
    logic [63:0] want, response_valid, response_ready;
    logic [63:0][11:0] loader_address, request_address;
    logic [63:0][31:0] response_word;
    logic [63:0] accepted_start;
    logic [63:0] vocabulary_weights;
    logic [127:0] rank_weights;

    wire start_accepted = start_valid && start_ready;
    wire cmd_valid = busy && next_command < (rank ? 13'd512 : 13'd4096);
    wire operand_accepted = operand_valid && operand_ready;
    wire packet_last = packet_beat == (rank ? 3'd3 : PAIR_VOCABULARY ? 3'd6 : 3'd7);
    wire final_operand = operand_last && operand_row == (rank ? 12'd127 : 12'd4095);

    assign start_ready = !busy && scan_ready;
    assign operand_valid = busy && packet_valid;
    assign operand_pair = operand_valid && PAIR_VOCABULARY && !rank;
    assign packet_ready = operand_ready && busy && packet_last;
    assign operand_last = packet_last && (!rank || (&packet_row[1:0]));
    assign operand_row = rank ? {2'b00, packet_row[11:2]} : packet_row;
    assign operand_index = rank ? {packet_row[1:0], packet_beat[1:0]} : {1'b0, packet_beat};
    assign scale_bank = rank ? next_command[5:3] : next_command[2:0];
    assign scale_address = rank ? 12'd1664 + {5'b0, next_command[12:6]}
                                : 12'd1152 + {2'b0, next_command[12:3]};
    assign ieee_scale = !rank ? packet_scale : packet_row[2] ? {16'b0, packet_scale[31:16]}
                                                            : {16'b0, packet_scale[15:0]};
    assign rank_weights = packet_weight[128 * packet_beat[1:0] +: 128];

    if (PAIR_VOCABULARY) begin : paired
        wire [127:0] pair_weights = packet_weight[128 * packet_beat[2:1] +: 128];
        assign vocabulary_weights = pair_weights[63:0];
        for (genvar lane = 0; lane < 16; ++lane) begin : extra_lane
            localparam int BIT = 64 + 8 * (lane / 2) + (lane % 2 == 0 ? 4 : 0);
            assign weight_extra[lane] = rank ? 4'd0 : pair_weights[BIT +: 4] ^ 4'h8;
        end
    end else begin : single
        assign vocabulary_weights = packet_weight[64 * packet_beat +: 64];
        assign weight_extra = '0;
    end

    for (genvar lane = 0; lane < 16; ++lane) begin : operand_lane
        localparam int BIT = 8 * (lane / 2) + (lane % 2 == 0 ? 4 : 0);
        wire [3:0] decoded = vocabulary_weights[BIT +: 4] ^ 4'h8;
        assign weight[lane] = rank ? rank_weights[8 * lane +: 8] : {{4{decoded[3]}}, decoded};
    end

    for (genvar bank = 0; bank < 64; ++bank) begin : rank_address
        // The loader's weight addresses occupy 0–1023 in both logical scans.
        // Scale commands already carry their final physical addresses.
        assign request_address[bank] = rank && loader_address[bank] < 12'd1024
                                     ? loader_address[bank] + 12'd1024 : loader_address[bank];
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            busy <= 0;
            error <= 0;
            rank <= 0;
            next_command <= 0;
            packet_beat <= 0;
        end else if (start_accepted) begin
            busy <= 1;
            error <= 0;
            rank <= start_rank;
            next_command <= 0;
            packet_beat <= 0;
        end else begin
            if (cmd_valid && cmd_ready) next_command <= next_command + 1'b1;
            if (cmd_error) error <= 1;
            if (operand_accepted) begin
                packet_beat <= packet_last ? 3'd0 : packet_beat + (operand_pair ? 3'd2 : 3'd1);
                if (scale_error) error <= 1;
                if (final_operand) busy <= 0;
            end
        end
    end

    w8_weight_scale_q24 scale (
        .fp32(!rank), .ieee_bits(ieee_scale), .scale_q24(row_scale_q24), .range_error(scale_error)
    );

    w8_x32_vocab_prefetch #(
        .WEIGHT_BANK_BASE(12'd0), .EXTERNAL_FABRIC(1), .ROW_STRIPES(8), .SCALE_BANKS(8), .ROW_SLOTS(ROW_SLOTS)
    ) loader (
        .clk, .reset, .address_cycles, .release_cycles, .read_cycles, .rom_allow_start,
        .scan_valid(start_valid && !busy), .scan_ready, .scan_index(12'd0),
        .cmd_valid, .cmd_ready, .cmd_error, .cmd_index(next_command[11:0]),
        .cmd_scale_bank(scale_bank), .cmd_scale_address(scale_address),
        .row_valid(packet_valid), .row_ready(packet_ready), .row_index(packet_row),
        .row_weights(packet_weight), .row_scale_fp32(packet_scale),
        .bank_dout('0), .bank_address(), .bank_start(), .bank_busy(), .bank_eval(), .bank_read(),
        .fabric_want(want), .fabric_address(loader_address), .fabric_start(accepted_start),
        .fabric_resp_valid(response_valid), .fabric_resp_ready(response_ready), .fabric_resp_word(response_word)
    );

    if (EXTERNAL_FABRIC) begin : external_fabric
        assign fabric_want = want;
        assign fabric_address = request_address;
        assign accepted_start = fabric_start;
        assign response_valid = fabric_resp_valid;
        assign fabric_resp_ready = response_ready;
        assign response_word = fabric_resp_word;
        assign bank_address = '0;
        assign bank_start = '0;
        assign bank_busy = '0;
        assign bank_eval = '0;
        assign bank_read = '0;
    end else begin : internal_fabric
        assign fabric_want = '0;
        assign fabric_address = '0;
        assign fabric_resp_ready = '0;
        assign bank_start = accepted_start;
        w8_x32_rom64_fabric #(.DIRECT_CAPTURE(DIRECT_CAPTURE)) fabric (
            .clk, .reset, .allow_start(rom_allow_start), .address_cycles, .release_cycles, .read_cycles,
            .want, .request_address, .response_valid, .response_ready, .response_word, .bank_dout,
            .bank_address, .bank_start(accepted_start), .bank_busy, .bank_eval, .bank_read
        );
    end
endmodule
