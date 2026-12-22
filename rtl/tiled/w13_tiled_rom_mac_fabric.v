`default_nettype none

// One pipelined MAC lane per ROM channel.
module w13_local_mac_lane (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               clear_acc,
    input  wire               en,
    input  wire               mode_int8,
    input  wire [31:0]        rom_word,
    input  wire [63:0]        act_vec,
    output reg  signed [23:0] acc_out
);
    `include "w13_dot.vh"

    wire signed [23:0] lane_inc = dot(rom_word, act_vec, mode_int8);
    reg signed [23:0] stage1_inc;
    reg               stage1_en;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            stage1_inc <= 24'sd0;
            stage1_en  <= 1'b0;
            acc_out    <= 24'sd0;
        end else begin
            stage1_inc <= lane_inc;
            stage1_en  <= en && !clear_acc;
            if (clear_acc)
                acc_out <= 24'sd0;
            else if (stage1_en)
                acc_out <= acc_out + stage1_inc;
        end
    end
endmodule

// Each channel selects one of nine words for its local MAC.
module w13_rom_mac_strip #(
    parameter integer CH_ID = 0,
    parameter integer BANKS_PER_CH = 9
) (
    input  wire               clk,
    input  wire               rst_n,
    // Compact broadcast control from central spine
    input  wire               eval_en,
    input  wire               ch_active,
    input  wire [3:0]         bank_sel,
    input  wire [11:0]        addr,
    // Local MAC control + broadcast activations
    input  wire               mac_clear,
    input  wire               mac_en,
    input  wire               mac_mode_int8,
    input  wire [63:0]        act_vec,
    // Outputs: local 24-bit accumulator + 15-bit scalar tap (used only on strip 0)
    output wire signed [23:0] acc_out,
    output reg  [14:0]        scalar_word_out
);
    wire [31:0] bank_dout [0:BANKS_PER_CH-1];

    genvar b;
    generate
        for (b = 0; b < BANKS_PER_CH; b = b + 1) begin : gen_bank
            localparam integer GLOBAL_ID = CH_ID * BANKS_PER_CH + b;
            wire bank_hit = ch_active && (bank_sel == b[3:0]);
            wire eval_p   = eval_en && bank_hit;

            w13_rom #(.WIDTH(12), .BANK(GLOBAL_ID)) u_rom (
                .en(eval_p), .addr(addr), .dout(bank_dout[b])
            );
        end
    endgenerate

    // Local 9:1 mux directly inside the strip
    reg [31:0] local_dout_comb;
    always @(*) begin
        case (bank_sel)
            4'd0: local_dout_comb = bank_dout[0];
            4'd1: local_dout_comb = bank_dout[1];
            4'd2: local_dout_comb = bank_dout[2];
            4'd3: local_dout_comb = bank_dout[3];
            4'd4: local_dout_comb = bank_dout[4];
            4'd5: local_dout_comb = bank_dout[5];
            4'd6: local_dout_comb = bank_dout[6];
            4'd7: local_dout_comb = bank_dout[7];
            default: local_dout_comb = bank_dout[8];
        endcase
    end

    // Register the local weight word before the MAC.
    reg [31:0] local_rom_word;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            local_rom_word  <= 32'd0;
            scalar_word_out <= 15'd0;
        end else if (eval_en) begin
            local_rom_word  <= local_dout_comb;
            scalar_word_out <= local_dout_comb[14:0];
        end
    end

    w13_local_mac_lane u_local_mac (
        .clk(clk),
        .rst_n(rst_n),
        .clear_acc(mac_clear),
        .en(mac_en),
        .mode_int8(mac_mode_int8),
        .rom_word(local_rom_word),
        .act_vec(act_vec),
        .acc_out(acc_out)
    );
endmodule

// Eight channels share the activation bus and scale unit.
module w13_tiled_rom_mac_fabric #(
    parameter integer NUM_CH = 8,
    parameter integer BANKS_PER_CH = 9
) (
    input  wire               clk,
    input  wire               rst_n,
    // ROM request interface (identical to w13_rom_fabric)
    input  wire               req_valid,
    input  wire [7:0]         req_ch_mask,
    input  wire [3:0]         req_bank_sel,
    input  wire [11:0]        req_addr,
    output wire               req_ready,
    output reg                rsp_valid,
    output wire [14:0]        rsp_ch0_scalar,
    // Local MAC control + broadcast activations
    input  wire               mac_clear,
    input  wire               mac_en,
    input  wire               mac_mode_int8,
    input  wire [63:0]        act_vec,
    // Shared mantissa+shift row-scale port
    input  wire               scale_en,
    input  wire [2:0]         scale_lane_sel,
    input  wire [14:0]        scale_mantissa,
    input  wire [4:0]         scale_shift,
    output wire [191:0]       acc_out,
    output reg  signed [31:0] scaled_q11_out
);
    localparam [0:0] S_IDLE = 1'b0;
    localparam [0:0] S_EVAL = 1'b1;

    reg        state;
    reg [7:0]  lat_ch_mask;
    reg [3:0]  lat_bank_sel;
    reg [11:0] lat_addr;

    assign req_ready = (state == S_IDLE);
    wire eval_en = (state == S_EVAL);

    wire signed [23:0] strip_acc [0:NUM_CH-1];
    wire [14:0]        strip_scalar [0:NUM_CH-1];

    genvar ch;
    generate
        for (ch = 0; ch < NUM_CH; ch = ch + 1) begin : gen_strip
            w13_rom_mac_strip #(
                .CH_ID(ch),
                .BANKS_PER_CH(BANKS_PER_CH)
            ) u_strip (
                .clk(clk),
                .rst_n(rst_n),
                .eval_en(eval_en),
                .ch_active(lat_ch_mask[ch]),
                .bank_sel(lat_bank_sel),
                .addr(lat_addr),
                .mac_clear(mac_clear),
                .mac_en(mac_en),
                .mac_mode_int8(mac_mode_int8),
                .act_vec(act_vec),
                .acc_out(strip_acc[ch]),
                .scalar_word_out(strip_scalar[ch])
            );
            assign acc_out[ch*24 +: 24] = strip_acc[ch];
        end
    endgenerate

    assign rsp_ch0_scalar = strip_scalar[0];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state        <= S_IDLE;
            lat_ch_mask  <= 8'd0;
            lat_bank_sel <= 4'd0;
            lat_addr     <= 12'd0;
            rsp_valid    <= 1'b0;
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
                    rsp_valid <= 1'b1;
                    state     <= S_IDLE;
                end
            endcase
        end
    end

    // Shared bit-exact mantissa+shift dequantizer
    reg signed [23:0] sel_acc;
    always @(*) begin
        case (scale_lane_sel)
            3'd0: sel_acc = strip_acc[0];
            3'd1: sel_acc = strip_acc[1];
            3'd2: sel_acc = strip_acc[2];
            3'd3: sel_acc = strip_acc[3];
            3'd4: sel_acc = strip_acc[4];
            3'd5: sel_acc = strip_acc[5];
            3'd6: sel_acc = strip_acc[6];
            default: sel_acc = strip_acc[7];
        endcase
    end

    wire signed [39:0] prod_40  = sel_acc * $signed({1'b0, scale_mantissa});
    wire signed [39:0] round_40 = (scale_shift == 5'd0) ? 40'sd0 : (40'sd1 <<< (scale_shift - 5'd1));
    wire signed [39:0] shifted  = (prod_40 + round_40) >>> scale_shift;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            scaled_q11_out <= 32'sd0;
        else if (scale_en)
            scaled_q11_out <= shifted[31:0];
    end
endmodule

`default_nettype wire
