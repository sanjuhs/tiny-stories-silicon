// One physical x32 adapter per mask ROM and a shared cap-eight start arbiter.
// The current request owner holds its route through response retirement.
module w8_x32_rom64_fabric #(
    parameter bit DIRECT_CAPTURE = 0
) (
    input  logic clk, reset,
    input  logic allow_start,
    input  logic [3:0] address_cycles, release_cycles, read_cycles,
    input  logic [63:0] want,
    input  logic [63:0][11:0] request_address,
    output logic [63:0] response_valid,
    input  logic [63:0] response_ready,
    output logic [63:0][31:0] response_word,
    input  logic [63:0][31:0] bank_dout,
    output logic [63:0][11:0] bank_address,
    output logic [63:0] bank_start, bank_busy, bank_eval, bank_read
);
    logic [63:0] bank_ready;
    w8_x32_start_cap8 arbiter (
        .clk, .reset, .want(allow_start ? want : 64'd0), .bank_ready, .start(bank_start)
    );

    for (genvar bank = 0; bank < 64; ++bank) begin : word_bank
        w8_x32_programmable_rom_read #(.DIRECT_CAPTURE(DIRECT_CAPTURE)) reader (
            .clk, .reset, .address_cycles, .release_cycles, .read_cycles,
            .req_valid(bank_start[bank]), .req_ready(bank_ready[bank]), .req_address(request_address[bank]),
            .resp_valid(response_valid[bank]), .resp_ready(response_ready[bank]), .resp_word(response_word[bank]),
            .bank_address(bank_address[bank]), .physical_busy(bank_busy[bank]), .eval_phase(bank_eval[bank]),
            .read_phase(bank_read[bank]), .bank_dout(bank_dout[bank])
        );
    end
endmodule
