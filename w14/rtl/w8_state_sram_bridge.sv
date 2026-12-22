module w8_state_sram_bridge #(
    parameter int BANKS = 14,
    parameter int WORD_ADDR_BITS = 10,
    localparam int BANK_BITS = BANKS > 1 ? $clog2(BANKS) : 1
) (
    input  logic clk,
    input  logic reset,

    input  logic                            req_valid,
    output logic                            req_ready,
    input  logic [BANK_BITS+WORD_ADDR_BITS-1:0] req_addr,
    input  logic                            req_write,
    input  logic [31:0]                     req_data,
    input  logic [31:0]                     req_bit_enable,

    output logic        resp_valid,
    input  logic        resp_ready,
    output logic        resp_error,
    output logic [31:0] resp_data,

    output logic [BANKS-1:0]          bank_enable,
    output logic                      bank_write,
    output logic [WORD_ADDR_BITS-1:0] bank_word_addr,
    output logic [31:0]               bank_write_data,
    output logic [31:0]               bank_bit_enable,
    input  logic [BANKS*32-1:0]       bank_read_data
);
    localparam logic [BANK_BITS:0] BANK_COUNT = (BANK_BITS+1)'(BANKS);
    logic [BANK_BITS-1:0] request_bank, response_bank;
    logic address_valid, take_request;
    logic pending, response_read, response_invalid;

    assign request_bank = req_addr[BANK_BITS+WORD_ADDR_BITS-1:WORD_ADDR_BITS];
    assign address_valid = {1'b0, request_bank} < BANK_COUNT;
    assign req_ready = !reset && (!pending || resp_ready);
    assign take_request = req_valid && req_ready;
    assign resp_valid = !reset && pending;
    assign resp_error = resp_valid && response_invalid;
    assign resp_data = resp_valid && response_read ? bank_read_data[32*response_bank +: 32] : 32'b0;

    assign bank_write = take_request && address_valid && req_write;
    assign bank_word_addr = req_addr[WORD_ADDR_BITS-1:0];
    assign bank_write_data = req_data;
    assign bank_bit_enable = req_bit_enable;

    always_comb begin
        bank_enable = '0;
        if (take_request && address_valid)
            bank_enable[request_bank] = 1'b1;
    end

    // An enabled physical read registers its word at this edge and holds the
    // output whenever disabled. No bank is enabled while a response is stalled.
    always_ff @(posedge clk) begin
        if (reset) begin
            pending <= 1'b0;
            response_invalid <= 1'b0;
            response_read <= 1'b0;
            response_bank <= '0;
        end else if (req_ready) begin
            pending <= req_valid;
            if (req_valid) begin
                response_invalid <= !address_valid;
                response_read <= !req_write && address_valid;
                response_bank <= request_bank;
            end
        end
    end
endmodule
