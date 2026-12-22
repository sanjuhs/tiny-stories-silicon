`default_nettype none

// Eight 32-bit channels, nine banks each. The channels share one address.
module w13_rom_fabric #(
    parameter integer NUM_CH = 8,
    parameter integer BANKS_PER_CH = 9
) (
    input  wire        clk,
    input  wire        rst_n,
    // 8-channel striped request interface
    input  wire        req_valid,
    input  wire [7:0]  req_ch_mask,       // which of the 8 channels are active
    input  wire [3:0]  req_bank_sel,      // 0..8 bank within each channel
    input  wire [11:0] req_addr,          // word address 0..4095 (shared across striped channels)
    output wire        req_ready,
    // Registered 256-bit response (8 x 32-bit words)
    output reg         rsp_valid,
    output reg  [255:0] rsp_data
);
    // Latch one request in IDLE, capture its response in EVAL.
    localparam [0:0] S_IDLE = 1'b0;
    localparam [0:0] S_EVAL = 1'b1;

    reg        state;
    reg [7:0]  lat_ch_mask;
    reg [3:0]  lat_bank_sel;
    reg [11:0] lat_addr;

    assign req_ready = (state == S_IDLE);

    wire [31:0] ch_mux_dout [0:NUM_CH-1];

    genvar ch, b;
    generate
        for (ch = 0; ch < NUM_CH; ch = ch + 1) begin : gen_ch
            wire [31:0] bank_dout [0:BANKS_PER_CH-1];
            for (b = 0; b < BANKS_PER_CH; b = b + 1) begin : gen_bank
                localparam integer GLOBAL_ID = ch * BANKS_PER_CH + b;
                wire bank_sel = lat_ch_mask[ch] && (lat_bank_sel == b[3:0]);
                wire eval_p   = (state == S_EVAL) && bank_sel;

                w13_rom #(.WIDTH(12), .BANK(GLOBAL_ID)) u_rom (
                    .en(eval_p), .addr(lat_addr), .dout(bank_dout[b])
                );
            end

            // Compact 9:1 channel output mux (only 1 bank active per channel)
            reg [31:0] ch_dout_comb;
            always @(*) begin
                case (lat_bank_sel)
                    4'd0: ch_dout_comb = bank_dout[0];
                    4'd1: ch_dout_comb = bank_dout[1];
                    4'd2: ch_dout_comb = bank_dout[2];
                    4'd3: ch_dout_comb = bank_dout[3];
                    4'd4: ch_dout_comb = bank_dout[4];
                    4'd5: ch_dout_comb = bank_dout[5];
                    4'd6: ch_dout_comb = bank_dout[6];
                    4'd7: ch_dout_comb = bank_dout[7];
                    default: ch_dout_comb = bank_dout[8];
                endcase
            end
            assign ch_mux_dout[ch] = ch_dout_comb;
        end
    endgenerate

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state        <= S_IDLE;
            lat_ch_mask  <= 8'd0;
            lat_bank_sel <= 4'd0;
            lat_addr     <= 12'd0;
            rsp_valid    <= 1'b0;
            rsp_data     <= 256'd0;
        end else begin
            rsp_valid <= 1'b0;
            case (state)
                S_IDLE: begin
                    if (req_valid) begin
                        lat_ch_mask  <= req_ch_mask;
                        lat_bank_sel <= req_bank_sel;
                        lat_addr     <= req_addr;
                        state        <= S_EVAL;
                    end
                end
                S_EVAL: begin
                    rsp_data <= {
                        ch_mux_dout[7], ch_mux_dout[6], ch_mux_dout[5], ch_mux_dout[4],
                        ch_mux_dout[3], ch_mux_dout[2], ch_mux_dout[1], ch_mux_dout[0]
                    };
                    rsp_valid <= 1'b1;
                    state     <= S_IDLE;
                end
            endcase
        end
    end
endmodule

`default_nettype wire
