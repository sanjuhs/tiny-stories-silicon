// A shared phase arbiter between the ROM start cap and the striped SRAM.
// Pending covers every accepted ROM start until its physical phases fall.
// Hold SRAM request until all accepted SRAM macro transactions have retired.
module w8_rom_sram_epoch (
    input  logic clk,
    input  logic reset,
    input  logic [3:0] guard_cycles,
    input  logic rom_transactions_pending,
    input  logic rom_eval_or_read,
    input  logic sram_epoch_req,
    output logic rom_allow_start,
    output logic sram_epoch_grant
);
    logic [3:0] quiet_cycles;
    wire rom_active = rom_transactions_pending || rom_eval_or_read;

    assign rom_allow_start = !reset && !sram_epoch_req;
    assign sram_epoch_grant = !reset && sram_epoch_req && !rom_active &&
                              quiet_cycles >= guard_cycles;

    // Start counting after pending transactions and pin activity have drained.
    // Saturation permits a guard change without wrapping the elapsed count.
    always_ff @(posedge clk) begin
        if (reset || !sram_epoch_req || rom_active)
            quiet_cycles <= '0;
        else if (quiet_cycles != 4'hf)
            quiet_cycles <= quiet_cycles + 1'b1;
    end
endmodule
