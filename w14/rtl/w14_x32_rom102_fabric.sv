// One physical controller per 128-Kibit macro. The eight arbiter groups each
// cover a first-plane block of eight banks and the matching second-plane block.
// A request implies that its consumer has reserved space for the direct capture.
module w14_x32_rom102_fabric #(
    parameter int BANKS = 102
) (
    input  logic clk, reset,
    input  logic allow_start,
    input  logic [3:0] address_cycles, release_cycles, read_cycles,
    input  logic [BANKS-1:0] want,
    input  logic [BANKS-1:0][11:0] request_address,
    output logic [BANKS-1:0] response_valid,
    output logic [BANKS-1:0][31:0] response_word,
    input  logic [BANKS-1:0][31:0] bank_dout,
    output logic [BANKS-1:0][11:0] bank_address,
    output logic [BANKS-1:0] bank_start, bank_busy, bank_eval, bank_read
);
    w14_x32_rom102_fabric_core #(.BANKS(BANKS)) fabric (
        .clk, .reset, .allow_start, .address_cycles, .release_cycles, .read_cycles,
        .bulk_want(want), .head_want('0), .owns_bulk(1'b1), .request_address,
        .response_valid, .response_word, .bank_dout, .bank_address, .bank_start, .bank_busy, .bank_eval, .bank_read
    );
endmodule

module w14_x32_rom102_fabric_core #(
    parameter int BANKS = 102,
    parameter bit SPLIT_OWNER_ARB = 0
) (
    input  logic clk, reset,
    input  logic allow_start,
    input  logic [3:0] address_cycles, release_cycles, read_cycles,
    input  logic [BANKS-1:0] bulk_want,
    input  logic [63:0] head_want,
    input  logic owns_bulk,
    input  logic [BANKS-1:0][11:0] request_address,
    output logic [BANKS-1:0] response_valid,
    output logic [BANKS-1:0][31:0] response_word,
    input  logic [BANKS-1:0][31:0] bank_dout,
    output logic [BANKS-1:0][11:0] bank_address,
    output logic [BANKS-1:0] bank_start, bank_busy, bank_eval, bank_read
);
    logic [127:0] grouped_want, grouped_ready, grouped_start;
    logic [BANKS-1:0] bank_ready;
    if (BANKS != 102 && BANKS != 100 && BANKS != 99 && BANKS != 97 && BANKS != 96)
        initial $fatal(1, "W14 ROM fabric supports 96, 97, 99, 100 or 102 physical banks");

    if (SPLIT_OWNER_ARB) begin : owner_grants
        w14_x32_owner_start_cap8 arbiter (
            .clk, .reset, .allow_start, .owns_bulk, .head_want, .bulk_want(grouped_want),
            .bank_ready(grouped_ready), .start(grouped_start)
        );
    end else begin : common_grants
        w8_x32_start_cap8 #(.BANKS_PER_GROUP(16)) arbiter (
            .clk, .reset, .want(grouped_want), .bank_ready(grouped_ready), .start(grouped_start)
        );
    end
    for (genvar group = 0; group < 8; ++group) begin : request_group
        for (genvar slot = 0; slot < 16; ++slot) begin : arbiter_slot
            localparam int BANK = group*8 + slot%8 + 64*(slot/8);
            localparam int REQUEST = group*16 + slot;
            // Keep virtual arbiter positions fixed across physical bank counts.
            if (BANK < BANKS) begin : used_bank
                assign grouped_want[REQUEST] = (SPLIT_OWNER_ARB || allow_start) && bulk_want[BANK];
                assign grouped_ready[REQUEST] = bank_ready[BANK];
                assign bank_start[BANK] = grouped_start[REQUEST];
            end else begin : unused_bank
                assign grouped_want[REQUEST] = 0;
                assign grouped_ready[REQUEST] = 0;
            end
        end
    end
    for (genvar bank = 0; bank < BANKS; ++bank) begin : word_bank
        w8_x32_programmable_rom_read #(.DIRECT_CAPTURE(1)) reader (
            .clk, .reset, .address_cycles, .release_cycles, .read_cycles,
            .req_valid(bank_start[bank]), .req_ready(bank_ready[bank]), .req_address(request_address[bank]),
            .resp_valid(response_valid[bank]), .resp_ready(1'b1), .resp_word(response_word[bank]),
            .bank_address(bank_address[bank]), .physical_busy(bank_busy[bank]), .eval_phase(bank_eval[bank]),
            .read_phase(bank_read[bank]), .bank_dout(bank_dout[bank])
        );
    end
endmodule

// Both owner candidates see one round-robin history. Select the current
// owner's winner after priority evaluation. Head candidates cannot suppress
// a second-plane grant, and a stopped owner cannot advance the pointer.
module w14_x32_owner_start_cap8 (
    input  logic clk, reset, allow_start, owns_bulk,
    input  logic [63:0] head_want,
    input  logic [127:0] bulk_want, bank_ready,
    output logic [127:0] start
);
    wire head_enable = !reset && allow_start && !owns_bulk;
    wire bulk_enable = !reset && allow_start && owns_bulk;
    for (genvar group = 0; group < 8; ++group) begin : bank_group
        logic [3:0] first_bank, selected_bank;
        logic [7:0] head_winner;
        logic [15:0] bulk_winner;
        wire [15:0] accepted = (bulk_winner & {16{bulk_enable}}) |
                               {8'b0, head_winner & {8{head_enable}}};
        assign start[group*16 +: 16] = accepted;

        w14_x32_owner_winner #(.SLOTS(8)) head (
            .first_bank,
            .eligible(head_want[group*8 +: 8] & bank_ready[group*16 +: 8]),
            .winner(head_winner)
        );
        w14_x32_owner_winner #(.SLOTS(16)) bulk (
            .first_bank,
            .eligible(bulk_want[group*16 +: 16] & bank_ready[group*16 +: 16]),
            .winner(bulk_winner)
        );

        always_comb begin
            selected_bank = '0;
            for (int slot = 0; slot < 16; ++slot)
                selected_bank |= accepted[slot] ? 4'(slot) : '0;
        end
        always_ff @(posedge clk) begin
            if (reset) first_bank <= 0;
            else if (|accepted) first_bank <= selected_bank + 1'b1;
        end
    end
endmodule

module w14_x32_owner_winner #(
    parameter int SLOTS = 16
) (
    input  logic [3:0] first_bank,
    input  logic [SLOTS-1:0] eligible,
    output logic [SLOTS-1:0] winner
);
    wire [SLOTS-1:0] preferred;
    wire [SLOTS-1:0] selection = |preferred ? preferred : eligible;
    for (genvar slot = 0; slot < SLOTS; ++slot) begin : bank_slot
        assign preferred[slot] = eligible[slot] && 4'(slot) >= first_bank;
        if (slot == 0) assign winner[slot] = selection[slot];
        else assign winner[slot] = selection[slot] && !(|selection[slot-1:0]);
    end
endmodule
