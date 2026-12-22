// Drive the production SRAM bridge with synchronous behavioral memory banks.
module w14_caravel_core_sram_fixture #(
    parameter bit PROFILE_10MHZ = 0
) (
    input  logic wb_clk_i, wb_rst_i,
    input  logic wbs_cyc_i, wbs_stb_i, wbs_we_i,
    input  logic [3:0] wbs_sel_i,
    input  logic [31:0] wbs_adr_i, wbs_dat_i,
    output logic wbs_ack_o,
    output logic [31:0] wbs_dat_o,
    output logic generation_error, story_busy,
    input  logic [98:0][31:0] bank_dout,
    output logic [98:0][11:0] bank_address,
    output logic [98:0] bank_start, bank_busy, bank_eval, bank_read
);
    logic mem_req_valid /* verilator public_flat_rd */;
    logic mem_req_ready /* verilator public_flat_rd */;
    logic [12:0] mem_req_address /* verilator public_flat_rd */;
    logic mem_req_write, mem_resp_valid, mem_resp_ready, mem_resp_error;
    logic [31:0] mem_req_data, mem_req_enable, mem_resp_data;
    logic [31:0] memory [7168] /* verilator public_flat_rd */;
    logic [6:0] sram_enable;
    logic sram_write;
    logic [9:0] sram_address;
    logic [31:0] sram_data, sram_bit_enable;
    logic [6:0][31:0] sram_read;

    w14_caravel_core #(.PROFILE_10MHZ(PROFILE_10MHZ)) core (
        .wb_clk_i, .wb_rst_i, .wbs_cyc_i, .wbs_stb_i, .wbs_we_i, .wbs_sel_i, .wbs_adr_i, .wbs_dat_i,
        .wbs_ack_o, .wbs_dat_o, .generation_error, .story_busy,
        .bank_dout, .bank_address, .bank_start, .bank_busy, .bank_eval, .bank_read,
        .mem_req_valid, .mem_req_ready, .mem_req_address, .mem_req_write, .mem_req_data, .mem_req_enable,
        .mem_resp_valid, .mem_resp_ready, .mem_resp_error, .mem_resp_data
    );

    w8_state_sram_bridge #(.BANKS(7)) bridge (
        .clk(wb_clk_i), .reset(wb_rst_i), .req_valid(mem_req_valid), .req_ready(mem_req_ready),
        .req_addr(mem_req_address), .req_write(mem_req_write), .req_data(mem_req_data), .req_bit_enable(mem_req_enable),
        .resp_valid(mem_resp_valid), .resp_ready(mem_resp_ready), .resp_error(mem_resp_error), .resp_data(mem_resp_data),
        .bank_enable(sram_enable), .bank_write(sram_write), .bank_word_addr(sram_address), .bank_write_data(sram_data),
        .bank_bit_enable(sram_bit_enable), .bank_read_data(sram_read)
    );

    for (genvar bank = 0; bank < 7; bank++) begin : sram
        wire [12:0] address = {3'(bank), sram_address};
        always_ff @(posedge wb_clk_i) begin
            if (sram_enable[bank]) begin
                if (sram_write) memory[address] <= (memory[address] & ~sram_bit_enable) | (sram_data & sram_bit_enable);
                else sram_read[bank] <= memory[address];
            end
        end
    end
endmodule
