`default_nettype none

// Portable simulation fixtures. The normal control run reads zeros.
// W13_TAGS exposes mux errors. W13_MATRIX_TEST loads striped weight images.
module w13_rom #(
    parameter integer WIDTH = 12,
    parameter integer BANK = 0
) (
    input wire en,
    input wire [WIDTH-1:0] addr,
    output wire [31:0] dout
);
`ifdef W13_MATRIX_TEST
    reg [31:0] mem [0:(1 << WIDTH)-1];
    initial $readmemh($sformatf("rom%0d_%0d.hex", WIDTH, BANK), mem);
    wire [31:0] word = mem[addr];
`elsif W13_TAGS
    wire [31:0] word = {8'ha5, BANK[7:0], {(16-WIDTH){1'b0}}, addr};
`else
    wire [31:0] word = 0;
`endif
    // Match the inactive bus values of the two architectural models.
    assign dout = en ? word : (WIDTH == 12 ? 32'hffff_ffff : 32'b0);
endmodule

module w13_state_bank #(parameter READ_ON_WRITE = 0) (
    input wire clk, en, we,
    input wire [3:0] mask,
    input wire [9:0] addr,
    input wire [31:0] din,
    output reg [31:0] dout
);
    reg [31:0] words [0:1023];
    integer i, lane;
    initial begin
        dout = 0;
        for (i = 0; i < 1024; i = i + 1) words[i] = 0;
    end
    always @(posedge clk) begin
        if (en) begin
            if (!we || READ_ON_WRITE) dout <= words[addr];
            for (lane = 0; lane < 4; lane = lane + 1)
                if (we && mask[lane])
                    words[addr][8*lane +: 8] <= din[8*lane +: 8];
        end
    end
endmodule

`default_nettype wire
