`default_nettype none

// Three single-port banks. A read is visible after its request edge.
module w13_sram_bridge (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        por_inhibit,
    // Single-port unified address space: 0..3071 (bank = addr[11:10], word = addr[9:0])
    input  wire        req_valid,
    input  wire        req_we,        // 1 = write, 0 = read
    input  wire [11:0] req_addr,      // 0..3071 (3 banks x 1024 words)
    input  wire [31:0] req_wdata,
    input  wire [3:0]  req_wstrb,
    output reg         rsp_valid,
    output wire [31:0] rsp_rdata
);
    wire [1:0] bank_id = req_addr[11:10];
    wire [9:0] word_ad = req_addr[9:0];
    wire [31:0] sram_do [0:2];
    reg  [1:0]  lat_bank;

    genvar i;
    generate
        for (i = 0; i < 3; i = i + 1) begin : gen_sram
            wire en_i = req_valid && !por_inhibit && (bank_id == i[1:0]);
            w13_state_bank u_sram (
                .clk(clk), .en(en_i), .we(req_we), .mask(req_wstrb),
                .addr(word_ad), .din(req_wdata), .dout(sram_do[i])
            );
        end
    endgenerate

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rsp_valid <= 1'b0;
            lat_bank  <= 2'd0;
        end else begin
            rsp_valid <= req_valid && !req_we && !por_inhibit;
            if (req_valid && !por_inhibit)
                lat_bank <= bank_id;
        end
    end

    assign rsp_rdata = (lat_bank == 2'd0) ? sram_do[0] :
                       (lat_bank == 2'd1) ? sram_do[1] : sram_do[2];
endmodule

`default_nettype wire
