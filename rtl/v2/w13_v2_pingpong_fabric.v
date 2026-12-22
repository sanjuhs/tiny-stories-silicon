`default_nettype none

// Alternate address parity to issue a request on each clock.
// A repeated parity inserts one bubble. Four auxiliary banks serve selector 8.
module w13_v2_pingpong_fabric #(
    parameter integer NUM_CH = 8
) (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         req_valid,
    input  wire [7:0]   req_ch_mask,
    input  wire [3:0]   req_bank_sel,   // 0..7 local, 8 shared
    input  wire [11:0]  req_addr,       // 12-bit word addr (LSB req_addr[0] selects Even/Odd bank)
    output wire         req_ready,
    output reg          rsp_valid,
    output reg  [255:0] rsp_data
);
    reg        prev_valid;
    reg        prev_parity;
    reg [7:0]  lat_ch_mask;
    reg [2:0]  lat_pair_sel; // 0..1 within channel (or 2 for shared head banks)
    reg        lat_parity;   // 0=Even bank, 1=Odd bank
    reg [12:0] lat_addr;

    wire same_parity_hazard = prev_valid && (req_addr[0] == prev_parity);
    assign req_ready = !same_parity_hazard;

    wire accept = req_valid && req_ready;
    // Bit 2 selects the bank pair. Bits 1 and 0 extend the address.
    wire [2:0] next_pair_sel = (req_bank_sel >= 4'd8) ? 3'd2 : {2'b00, req_bank_sel[2]};
    wire [12:0] next_rom_addr = {req_bank_sel[1:0], req_addr[11:1]};

    wire [31:0] ch_mux_dout [0:NUM_CH-1];
    wire [31:0] shared_dout [0:3];

    // 4 shared vocab/head banks (2 Even + 2 Odd)
    genvar sb;
    generate
        for (sb = 0; sb < 4; sb = sb + 1) begin : gen_shared
            wire sb_hit = prev_valid && (lat_pair_sel == 3'd2) && (lat_parity == sb[0]) && lat_ch_mask[{2'b0, sb[1]}];
            w13_rom #(.WIDTH(13), .BANK(32 + sb)) u_rom (
                .en(sb_hit), .addr(lat_addr), .dout(shared_dout[sb])
            );
        end
    endgenerate

    // 8 channels x 4 banks (2 Even + 2 Odd per channel = 32 banks)
    genvar ch, b;
    generate
        for (ch = 0; ch < NUM_CH; ch = ch + 1) begin : gen_ch
            wire [31:0] bank_dout [0:3];
            for (b = 0; b < 4; b = b + 1) begin : gen_bank
                // b=0: pair 0 Even, b=1: pair 0 Odd, b=2: pair 1 Even, b=3: pair 1 Odd
                wire b_hit = prev_valid && lat_ch_mask[ch] && (lat_pair_sel == {2'b00, b[1]}) && (lat_parity == b[0]);
                w13_rom #(.WIDTH(13), .BANK(ch * 4 + b)) u_rom (
                    .en(b_hit), .addr(lat_addr), .dout(bank_dout[b])
                );
            end

            // Compact 4:1 local channel mux
            wire [1:0] sub_sel = {lat_pair_sel[0], lat_parity};
            reg  [31:0] ch_dout_comb;
            always @(*) begin
                if (lat_pair_sel == 3'd2) begin
                    ch_dout_comb = lat_parity ? shared_dout[ch[0]*2 + 1] : shared_dout[ch[0]*2];
                end else begin
                    case (sub_sel)
                        2'd0: ch_dout_comb = bank_dout[0];
                        2'd1: ch_dout_comb = bank_dout[1];
                        2'd2: ch_dout_comb = bank_dout[2];
                        default: ch_dout_comb = bank_dout[3];
                    endcase
                end
            end
            assign ch_mux_dout[ch] = ch_dout_comb;
        end
    endgenerate

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            prev_valid   <= 1'b0;
            prev_parity  <= 1'b0;
            lat_ch_mask  <= 8'd0;
            lat_pair_sel <= 3'd0;
            lat_parity   <= 1'b0;
            lat_addr     <= 13'd0;
            rsp_valid    <= 1'b0;
            rsp_data     <= 256'd0;
        end else begin
            // Capture response from currently evaluating parity banks
            rsp_valid <= prev_valid;
            if (prev_valid) begin
                rsp_data <= {
                    ch_mux_dout[7], ch_mux_dout[6], ch_mux_dout[5], ch_mux_dout[4],
                    ch_mux_dout[3], ch_mux_dout[2], ch_mux_dout[1], ch_mux_dout[0]
                };
            end
            // Launch next request immediately on opposite parity bank
            if (accept) begin
                prev_valid   <= 1'b1;
                prev_parity  <= req_addr[0];
                lat_ch_mask  <= req_ch_mask;
                lat_pair_sel <= next_pair_sel;
                lat_parity   <= req_addr[0];
                lat_addr     <= next_rom_addr;
            end else begin
                prev_valid   <= 1'b0;
            end
        end
    end
endmodule

`default_nettype wire
