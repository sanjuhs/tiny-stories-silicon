`default_nettype none
// One full-width AXI4 beat per transaction, ID zero. Fill before checking
// so an aliased address cannot pass by immediately reading back its own write.
module memory_sweep #(
    parameter INDEX_BITS = 17,    // 2^17 beats x 16 bytes = 2 MiB
    parameter TIMEOUT_BITS = 27
) (
    input  wire clk, reset, calibrated,
    output wire [27:0] address,
    output wire [127:0] wdata,
    output wire awvalid, wvalid, bready, arvalid, rready,
    input  wire awready, wready, bvalid, arready, rvalid, rlast,
    input  wire [3:0] bid, rid,
    input  wire [1:0] bresp, rresp,
    input  wire [127:0] rdata,
    output wire passed,
    output reg  failed
);
    localparam [2:0] CALIBRATE=0, WRITE=1, WRITE_ACK=2, READ=3, CHECK=4, DONE=5;
    reg [2:0] state;
    reg [INDEX_BITS-1:0] index;
    reg [TIMEOUT_BITS-1:0] stall;
    reg addr_sent, data_sent, invert;

    assign address = {{(24-INDEX_BITS){1'b0}}, index, 4'b0000};
    wire [31:0] tag = {4'b0, address};
    wire [127:0] pattern = {tag, ~tag, tag ^ 32'ha55a3cc3, tag ^ 32'h69c3965a};
    assign wdata = invert ? ~pattern : pattern;
    assign awvalid = state == WRITE && !addr_sent;
    assign wvalid  = state == WRITE && !data_sent;
    assign bready  = state == WRITE_ACK;
    assign arvalid = state == READ;
    assign rready  = state == CHECK;
    assign passed  = state == DONE && !failed;

    always @(posedge clk) begin
        if (reset) begin
            state <= CALIBRATE;
            index <= 0;
            invert <= 0;
            addr_sent <= 0;
            data_sent <= 0;
            failed <= 0;
            stall <= 0;
        end else begin
            // A timeout latches an error without dropping an outstanding VALID.
            if (state == DONE || (awvalid && awready) || (wvalid && wready) ||
                (bvalid && bready) || (arvalid && arready) || (rvalid && rready))
                stall <= 0;
            else if (&stall) failed <= 1;
            else stall <= stall + 1'b1;
            if (state != CALIBRATE && !calibrated) failed <= 1;

            case (state)
                CALIBRATE: if (calibrated) state <= WRITE;
                WRITE: begin
                    if (awready) addr_sent <= 1;
                    if (wready) data_sent <= 1;
                    if ((addr_sent || awready) && (data_sent || wready)) state <= WRITE_ACK;
                end
                WRITE_ACK: if (bvalid) begin
                    addr_sent <= 0;
                    data_sent <= 0;
                    if (bid != 0 || bresp != 0) failed <= 1;
                    index <= index + 1'b1;
                    state <= (&index) ? READ : WRITE;
                end
                READ: if (arready) state <= CHECK;
                CHECK: if (rvalid) begin
                    if (rid != 0 || rresp != 0 || !rlast || rdata != wdata) failed <= 1;
                    index <= index + 1'b1;
                    if (&index) begin
                        invert <= 1;
                        state <= invert ? DONE : WRITE;
                    end else state <= READ;
                end
                DONE: state <= DONE;
                default: begin failed <= 1; state <= DONE; end
            endcase
        end
    end
endmodule
`default_nettype wire
