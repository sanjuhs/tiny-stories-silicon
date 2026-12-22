// A start pulse is issued only when the corresponding bank advertises ready.
// The eight groups arbitrate independently so the worst edge launches eight reads.
module w8_x32_start_cap8 #(
    parameter int BANKS_PER_GROUP = 8,
    localparam int BANKS = 8 * BANKS_PER_GROUP,
    localparam int INDEX_BITS = $clog2(BANKS_PER_GROUP)
) (
    input  logic clk,
    input  logic reset,
    input  logic [BANKS-1:0] want,
    input  logic [BANKS-1:0] bank_ready,
    output logic [BANKS-1:0] start
);
    if (BANKS_PER_GROUP != 8 && BANKS_PER_GROUP != 16)
        initial $fatal(1, "ROM start group must have 8 or 16 slots");
    for (genvar group = 0; group < 8; ++group) begin : bank_group
        wire [BANKS_PER_GROUP-1:0] eligible = want[group*BANKS_PER_GROUP +: BANKS_PER_GROUP] &
                                             bank_ready[group*BANKS_PER_GROUP +: BANKS_PER_GROUP];
        logic [INDEX_BITS-1:0] first_bank, selected_bank;
        wire [BANKS_PER_GROUP-1:0] preferred, selected;
        wire [BANKS_PER_GROUP-1:0] selection = |preferred ? preferred : eligible;

        // Search from the round-robin pointer to the end, then wrap to zero.
        // Constant priority positions avoid a chain of variable-index reads.
        for (genvar slot = 0; slot < BANKS_PER_GROUP; ++slot) begin : priority_slot
            if (slot == BANKS_PER_GROUP - 1) assign preferred[slot] = eligible[slot];
            else assign preferred[slot] = eligible[slot] && INDEX_BITS'(slot) >= first_bank;
            if (slot == 0) begin : first_slot
                assign selected[slot] = selection[slot];
            end else begin : remaining_slots
                assign selected[slot] = selection[slot] && !(|selection[slot-1:0]);
            end
        end

        always_comb begin
            selected_bank = '0;
            for (int slot = 0; slot < BANKS_PER_GROUP; ++slot)
                selected_bank |= selected[slot] ? INDEX_BITS'(slot) : '0;
        end
        assign start[group*BANKS_PER_GROUP +: BANKS_PER_GROUP] = reset ? '0 : selected;
        always_ff @(posedge clk) begin
            if (reset)
                first_bank <= '0;
            else if (|selected)
                first_bank <= selected_bank + 1'b1;
        end
    end
endmodule
