// One direct-capture fabric serves either the output head or recurrent bulk
// reads. Phase counts remain stable through physical reads. A select drains
// the current owner's work and wins over any new start on the handoff edge.
// Drive select_valid independently of ready and physical start signals.
module w14_x32_shared_rom #(
    parameter int BANKS = 102,
    parameter int ROW_SLOTS = 4,
    parameter bit SPLIT_OWNER_ARB = 0,
    parameter bit PAIR_VOCABULARY = 0
) (
    input  logic clk, reset,
    input  logic rom_allow_start,
    input  logic [3:0] address_cycles, release_cycles, read_cycles,
    input  logic select_valid, select_bulk,
    output logic select_ready, bulk_owner,
    input  logic head_start_valid, head_start_rank,
    output logic head_start_ready, head_busy, head_error,
    output logic operand_valid,
    input  logic operand_ready,
    output logic operand_last,
    output logic [11:0] operand_row,
    output logic [3:0] operand_index,
    output logic [15:0][7:0] weight,
    output logic operand_pair,
    output logic [15:0][3:0] weight_extra,
    output logic [23:0] row_scale_q24,
    input  logic bulk_idle,
    input  logic [BANKS-1:0] bulk_want,
    input  logic [BANKS-1:0][11:0] bulk_address,
    input  logic [BANKS-1:0] bulk_response_ready,
    output logic [BANKS-1:0] bulk_start, bulk_response_valid,
    output logic [BANKS-1:0][31:0] bulk_response_word,
    input  logic [BANKS-1:0][31:0] bank_dout,
    output logic [BANKS-1:0][11:0] bank_address,
    output logic [BANKS-1:0] bank_start, bank_busy, bank_eval, bank_read
);
    logic owns_bulk, head_idle;
    logic [63:0] head_want, head_start, head_response_valid, head_response_ready;
    logic [63:0][11:0] head_address;
    logic [BANKS-1:0] response_valid;
    logic [BANKS-1:0][11:0] request_address;
    logic [BANKS-1:0][31:0] response_word;
    wire [BANKS-1:0] reserved_bulk_want = bulk_want & bulk_response_ready;
    wire [63:0] head_request = {64{!owns_bulk}} & head_want;
    // The default applies ownership before the legacy arbiter. The optional
    // split arbiter applies the owner after each priority selection.
    wire [BANKS-1:0] arbiter_want = (SPLIT_OWNER_ARB || owns_bulk)
                                    ? reserved_bulk_want : {{(BANKS - 64){1'b0}}, head_request};
    wire switch_owner = select_valid && select_ready;
    wire head_owns_commands = !reset && !owns_bulk && !select_valid;

    // bulk_idle means the current bulk command has stopped issuing and its
    // consumer is drained. The fabric independently waits for physical reads.
    assign select_ready = !reset && (owns_bulk ? bulk_idle : head_idle) &&
                          !(|bank_busy) && !(|response_valid);
    assign bulk_owner = !reset && owns_bulk;
    assign head_start_ready = head_owns_commands && head_idle;
    always_ff @(posedge clk) begin
        if (reset) owns_bulk <= 0;
        else if (switch_owner) owns_bulk <= select_bulk;
    end

    // Only granted banks latch an address. Qualify the head address at each
    // bank so the shared owner does not directly drive all 768 address selects.
    for (genvar bank = 0; bank < 64; ++bank) begin : head_address_select
        assign request_address[bank] = head_request[bank] ? head_address[bank] : bulk_address[bank];
    end
    assign request_address[BANKS-1:64] = bulk_address[BANKS-1:64];
    assign head_start = owns_bulk ? '0 : bank_start[63:0];
    assign head_response_valid = owns_bulk ? '0 : response_valid[63:0];
    assign bulk_start = bulk_owner ? bank_start : '0;
    assign bulk_response_valid = bulk_owner ? response_valid : '0;
    assign bulk_response_word = response_word;

    w14_x32_head_feed #(.ROW_SLOTS(ROW_SLOTS), .EXTERNAL_FABRIC(1), .PAIR_VOCABULARY(PAIR_VOCABULARY)) head (
        .clk, .reset, .address_cycles, .release_cycles, .read_cycles, .rom_allow_start,
        .start_valid(head_start_valid && head_owns_commands), .start_rank(head_start_rank),
        .start_ready(head_idle), .busy(head_busy), .error(head_error),
        .operand_valid, .operand_ready, .operand_last, .operand_row, .operand_index, .weight,
        .operand_pair, .weight_extra, .row_scale_q24,
        .bank_dout('0), .bank_address(), .bank_start(), .bank_busy(), .bank_eval(), .bank_read(),
        .fabric_want(head_want), .fabric_address(head_address), .fabric_start(head_start),
        .fabric_resp_valid(head_response_valid), .fabric_resp_ready(head_response_ready),
        .fabric_resp_word(response_word[63:0])
    );

    w14_x32_rom102_fabric_core #(.BANKS(BANKS), .SPLIT_OWNER_ARB(SPLIT_OWNER_ARB)) fabric (
        .clk, .reset, .allow_start(rom_allow_start && !switch_owner), .address_cycles, .release_cycles, .read_cycles,
        .bulk_want(arbiter_want), .head_want, .owns_bulk, .request_address,
        .response_valid, .response_word, .bank_dout,
        .bank_address, .bank_start, .bank_busy, .bank_eval, .bank_read
    );

`ifndef SYNTHESIS
    // Reservation must exist before launch and remain until the capture edge.
    always_ff @(posedge clk) begin
        if (!reset) begin
            assert (!bulk_owner || !(|((bank_busy | bulk_response_valid) & ~bulk_response_ready)))
                else $fatal(1, "In-flight bulk ROM read requires reserved storage");
            assert (!(|(head_response_valid & ~head_response_ready)))
                else $fatal(1, "Head ROM response requires reserved storage");
        end
    end
`endif
endmodule
