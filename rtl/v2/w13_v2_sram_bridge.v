`default_nettype none

// The V2 bridge registers the read response for an extra cycle.
module w13_v2_sram_bridge (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        por_inhibit,
    input  wire        req_valid,
    input  wire        req_we,
    input  wire [11:0] req_addr,
    input  wire [31:0] req_wdata,
    input  wire [3:0]  req_wstrb,
    output reg         rsp_valid,
    output reg  [31:0] rsp_rdata
);
    wire [1:0] bank_sel = req_addr[11:10];
    wire [9:0] word_off = req_addr[9:0];
    wire       safe_en  = req_valid && !por_inhibit;
    wire [3:0] wmask_i  = req_we ? req_wstrb : 4'b0000;

    wire [31:0] b_dout [0:2];
    reg  [1:0]  lat_bank;

    genvar b;
    generate
        for (b = 0; b < 3; b = b + 1) begin : gen_sram
            wire b_en = safe_en && (bank_sel == b[1:0]);
            w13_state_bank #(.READ_ON_WRITE(1)) u_sram (
                .clk(clk), .en(b_en), .we(req_we), .mask(wmask_i),
                .addr(word_off), .din(req_wdata), .dout(b_dout[b])
            );
        end
    endgenerate

    reg pend_read;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            lat_bank  <= 2'd0;
            pend_read <= 1'b0;
            rsp_valid <= 1'b0;
            rsp_rdata <= 32'd0;
        end else begin
            pend_read <= safe_en && !req_we;
            if (safe_en)
                lat_bank <= bank_sel;
            rsp_valid <= pend_read;
            if (pend_read) begin
                case (lat_bank)
                    2'd0: rsp_rdata <= b_dout[0];
                    2'd1: rsp_rdata <= b_dout[1];
                    default: rsp_rdata <= b_dout[2];
                endcase
            end
        end
    end
endmodule

`default_nettype wire
