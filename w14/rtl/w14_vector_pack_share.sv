// One packed activation buffer serves the matrix, FFN and output head.
// Request: start, release, base, length, packed source, source peak,
// beat index, done ready. Status: start ready, done valid, done error.
module w14_vector_pack_share (
    input  logic clk, reset,
    input  logic [2:0][61:0] request,
    output logic [2:0][2:0] status,
    output logic [15:0][7:0] activation,
    output logic [31:0] peak_q16,
    output logic mem_req_valid,
    input  logic mem_req_ready,
    output logic [12:0] mem_addr,
    input  logic mem_resp_valid,
    output logic mem_resp_ready,
    input  logic mem_resp_error,
    input  logic [31:0] mem_read_data
);
    logic owned, offered;
    logic [1:0] owner, selected;
    logic [61:0] command;
    logic start, release_owner, source_packed, done_ready;
    logic start_ready, done_valid, done_error;
    logic [12:0] base;
    logic [8:0] length;
    logic [31:0] source_peak;
    logic [3:0] beat_index;

    always_comb begin
        selected = owner;
        offered = 0;
        if (!owned) begin
            for (int client = 0; client < 3; ++client) begin
                if (!offered && request[client][61]) begin
                    selected = 2'(client);
                    offered = 1;
                end
            end
        end
    end

    assign command = request[selected];
    assign {start, release_owner, base, length, source_packed, source_peak, beat_index, done_ready} = command;
    wire acquire = !owned && offered && start_ready;

    always_comb begin
        status = '0;
        if (acquire) status[selected][2] = 1;
        if (owned) status[owner][1:0] = {done_valid, done_error};
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            owned <= 0;
            owner <= 0;
        end else if (acquire) begin
            owned <= 1;
            owner <= selected;
        end else if (owned && release_owner) begin
            owned <= 0;
        end
    end

    // Done retires the SRAM scan. Ownership continues through the projection
    // so a waiting client cannot replace the beats while they are in use.
    w14_sram_vector_int8 packer (
        .clk, .reset, .start_valid(!owned && offered && start), .start_ready,
        .vector_base(base), .vector_length(length), .source_packed, .source_peak_q16(source_peak),
        .beat_index, .activation, .peak_q16, .done_valid, .done_error, .done_ready,
        .mem_req_valid, .mem_req_ready, .mem_addr, .mem_resp_valid, .mem_resp_ready,
        .mem_resp_error, .mem_read_data
    );

`ifndef SYNTHESIS
    assert property (@(posedge clk) disable iff (reset)
        owned && release_owner |-> start_ready && !mem_req_valid && !mem_resp_ready)
        else $fatal(1, "Packed activation released before its SRAM scan drained");
`endif
endmodule
