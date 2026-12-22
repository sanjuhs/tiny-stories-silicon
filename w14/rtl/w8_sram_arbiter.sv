// Share the single-port state banks among the recurrent head, vector units, and output policy.
module w8_sram_arbiter #(
    parameter int CLIENTS = 4,
    parameter int ADDR_BITS = 15,
    localparam int OWNER_BITS = CLIENTS > 1 ? $clog2(CLIENTS) : 1
) (
    input  logic clk,
    input  logic reset,
    input  logic [CLIENTS-1:0] req_valid,
    output logic [CLIENTS-1:0] req_ready,
    input  logic [CLIENTS-1:0][ADDR_BITS-1:0] req_address,
    input  logic [CLIENTS-1:0] req_write,
    input  logic [CLIENTS-1:0][31:0] req_data,
    input  logic [CLIENTS-1:0][31:0] req_enable,
    output logic [CLIENTS-1:0] resp_valid,
    input  logic [CLIENTS-1:0] resp_ready,
    output logic resp_error,
    output logic [31:0] resp_data,
    output logic mem_req_valid,
    input  logic mem_req_ready,
    output logic [ADDR_BITS-1:0] mem_req_address,
    output logic mem_req_write,
    output logic [31:0] mem_req_data,
    output logic [31:0] mem_req_enable,
    input  logic mem_resp_valid,
    output logic mem_resp_ready,
    input  logic mem_resp_error,
    input  logic [31:0] mem_resp_data
);
    logic [OWNER_BITS-1:0] next_client, response_owner, locked_client, selected;
    logic pending, grant_locked, found;
    wire retire = mem_resp_valid && mem_resp_ready;
    wire accept = mem_req_valid && mem_req_ready;

    function automatic logic [OWNER_BITS-1:0] successor(input logic [OWNER_BITS-1:0] client);
        successor = client == OWNER_BITS'(CLIENTS - 1) ? 0 : client + 1'b1;
    endfunction

    always_comb begin : arbitration
        logic [OWNER_BITS-1:0] candidate;
        selected = locked_client;
        found = grant_locked;
        candidate = next_client;
        for (int i = 0; i < CLIENTS; ++i) begin
            if (!found && req_valid[candidate]) begin
                selected = candidate;
                found = 1;
            end
            candidate = successor(candidate);
        end
    end

    assign mem_req_valid = !reset && found && (!pending || retire);
    assign mem_req_address = req_address[selected];
    assign mem_req_write = req_write[selected];
    assign mem_req_data = req_data[selected];
    assign mem_req_enable = req_enable[selected];
    assign mem_resp_ready = !reset && pending && resp_ready[response_owner];
    assign resp_error = mem_resp_error;
    assign resp_data = mem_resp_data;

    always_comb begin
        req_ready = 0;
        resp_valid = 0;
        if (accept) req_ready[selected] = 1;
        if (!reset && pending && mem_resp_valid) resp_valid[response_owner] = 1;
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            next_client <= 0;
            response_owner <= 0;
            locked_client <= 0;
            grant_locked <= 0;
            pending <= 0;
        end else begin
            if (mem_req_valid) begin
                locked_client <= selected;
                grant_locked <= !mem_req_ready;
            end
            if (accept) begin
                pending <= 1;
                response_owner <= selected;
                next_client <= successor(selected);
            end else if (retire) begin
                pending <= 0;
            end
        end
    end
endmodule
