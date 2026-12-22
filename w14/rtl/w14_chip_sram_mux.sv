// External clients acquire the SRAM epoch for a transaction at a time.
// The FFN backend acquires the same epoch before asserting its own request.
module w14_chip_sram_mux #(
    parameter int EXTERNAL_CLIENTS = 4,
    localparam int CLIENTS = EXTERNAL_CLIENTS + 1
) (
    input  logic clk, reset,
    input  logic backend_valid,
    input  logic [EXTERNAL_CLIENTS-1:0] external_valid,
    output logic [CLIENTS-1:0] req_ready,
    input  logic [CLIENTS-1:0][12:0] req_address,
    input  logic [CLIENTS-1:0] req_write,
    input  logic [CLIENTS-1:0][31:0] req_data, req_enable,
    output logic [CLIENTS-1:0] resp_valid,
    input  logic [CLIENTS-1:0] resp_ready,
    output logic resp_error,
    output logic [31:0] resp_data,
    output logic external_epoch_request,
    input  logic sram_epoch_granted,
    output logic mem_req_valid,
    input  logic mem_req_ready,
    output logic [12:0] mem_req_address,
    output logic mem_req_write,
    output logic [31:0] mem_req_data, mem_req_enable,
    input  logic mem_resp_valid,
    output logic mem_resp_ready,
    input  logic mem_resp_error,
    input  logic [31:0] mem_resp_data
);
    // Client zero is the backend. The higher indices are the external clients.
    logic external_pending;
    wire external_accept = |(external_valid & req_ready[CLIENTS-1:1]);
    wire external_retire = |(resp_valid[CLIENTS-1:1] & resp_ready[CLIENTS-1:1]);
    assign external_epoch_request = !reset && (external_pending || |external_valid);

    w8_sram_arbiter #(.CLIENTS(CLIENTS), .ADDR_BITS(13)) arbiter (
        .clk, .reset, .req_valid({external_valid & {EXTERNAL_CLIENTS{sram_epoch_granted}}, backend_valid}),
        .req_ready, .req_address, .req_write, .req_data, .req_enable, .resp_valid, .resp_ready, .resp_error, .resp_data,
        .mem_req_valid, .mem_req_ready, .mem_req_address, .mem_req_write, .mem_req_data, .mem_req_enable,
        .mem_resp_valid, .mem_resp_ready, .mem_resp_error, .mem_resp_data
    );

    always_ff @(posedge clk) begin
        if (reset) external_pending <= 0;
        else if (external_accept) external_pending <= 1;
        else if (external_retire) external_pending <= 0;
    end
endmodule
