// W14 Wishbone generation control, sampling, and text output for the frozen ROM.
module w14_caravel_story_control (
    input  logic wb_clk_i, wb_rst_i,
    input  logic wbs_cyc_i, wbs_stb_i, wbs_we_i,
    input  logic [3:0] wbs_sel_i,
    input  logic [31:0] wbs_adr_i, wbs_dat_i,
    output logic wbs_ack_o,
    output logic [31:0] wbs_dat_o,
    output logic generation_error, story_busy, cancel,
    output logic command_valid,
    input  logic command_ready,
    output logic [1:0] command_operation,
    output logic [3:0] command_pass,
    output logic [11:0] command_token,
    output logic [14:0] command_state_base,
    output logic command_q5,
    input  logic command_done_valid,
    output logic command_done_ready,
    input  logic command_done_error,
    input  logic logit_valid,
    output logic logit_ready,
    input  logic [11:0] logit_token,
    input  logic signed [31:0] logit_q16,
    input  logic logit_last,
    output logic rom_req_valid,
    input  logic rom_req_ready,
    output logic [20:0] rom_address,
    input  logic rom_byte_valid,
    output logic rom_byte_ready,
    input  logic [7:0] rom_byte,
    input  logic rom_byte_error,
    output logic mem_req_valid,
    input  logic mem_req_ready,
    output logic [14:0] mem_req_address,
    output logic mem_req_write,
    output logic [31:0] mem_req_data, mem_req_enable,
    input  logic mem_resp_valid,
    output logic mem_resp_ready,
    input  logic mem_resp_error,
    input  logic [31:0] mem_resp_data
);
    // All story tables are within a 256 KiB window of the raw99 address space.
    localparam logic [20:0] STORY_ROM_BASE = 21'd1508188;
    logic [17:0] story_rom_address;
    assign rom_address = STORY_ROM_BASE + {3'b0, story_rom_address};

    tinystories_caravel_story_replay #(
        .STORY_POLICY(1'b1), .SEQUENCE_INFERENCE(1'b1), .DRAIN_HOST_CANCEL(1'b1), .Q5_PASS_MASK(10'h00f),
        .POLICY_SRAM_BASE(6910), .SAMPLER_BASE(18'(1541468 - STORY_ROM_BASE)),
        .TOKEN_CLASS_BASE(18'(1542492 - STORY_ROM_BASE)), .LENGTHS_BASE(21'd1508190 - STORY_ROM_BASE),
        .OFFSETS_BASE(21'd1510238 - STORY_ROM_BASE), .TEXT_BASE(21'd1510752 - STORY_ROM_BASE),
        .INFERENCE_PASSES(6), .INFERENCE_STATE_HEADS(16), .INFERENCE_STATE_LIMIT_WORDS(5446),
        .INFERENCE_SRAM_BANKS(7)
    ) story (
        .wb_clk_i, .wb_rst_i, .wbs_cyc_i, .wbs_stb_i, .wbs_we_i, .wbs_sel_i, .wbs_adr_i, .wbs_dat_i,
        .wbs_ack_o, .wbs_dat_o, .generation_error, .story_busy,
        .logit_valid, .logit_ready, .logit_token, .logit_q16, .logit_keep(1'b1), .logit_last,
        .rom_reset(cancel), .rom_req_valid, .rom_req_ready, .rom_address(story_rom_address),
        .rom_byte_valid, .rom_byte_ready, .rom_byte, .rom_byte_error,
        .policy_mem_valid(mem_req_valid), .policy_mem_ready(mem_req_ready), .policy_mem_addr(mem_req_address),
        .policy_mem_write(mem_req_write), .policy_mem_data(mem_req_data), .policy_mem_enable(mem_req_enable),
        .policy_mem_resp_valid(mem_resp_valid), .policy_mem_resp_ready(mem_resp_ready),
        .policy_mem_resp_error(mem_resp_error), .policy_mem_read_data(mem_resp_data),
        .arithmetic_command_valid(command_valid), .arithmetic_command_ready(command_ready),
        .arithmetic_command_operation(command_operation), .arithmetic_command_pass(command_pass),
        .arithmetic_command_token(command_token), .arithmetic_command_state_base(command_state_base),
        .arithmetic_command_q5(command_q5), .arithmetic_done_valid(command_done_valid),
        .arithmetic_done_ready(command_done_ready), .arithmetic_done_error(command_done_error)
    );
endmodule
