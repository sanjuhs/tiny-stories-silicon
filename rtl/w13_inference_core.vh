`default_nettype none

// Shared Wishbone controller for the baseline, tiled, and V2 experiments.
// Include through exactly one .v entry point. See README.md for file lists.
// This is a schedule and control prototype. The embedding stimulus and
// partial arithmetic below do not implement full integer RWKV inference.
module w13_inference_core #(
    parameter [31:0] BASE_ADDR = 32'h3000_0000
) (
    input  wire        wb_clk_i,
    input  wire        wb_rst_i,
    input  wire        por_inhibit,
    input  wire        wbs_cyc_i,
    input  wire        wbs_stb_i,
    input  wire        wbs_we_i,
    input  wire [3:0]  wbs_sel_i,
    input  wire [31:0] wbs_dat_i,
    input  wire [31:0] wbs_adr_i,
    output reg         wbs_ack_o,
    output reg  [31:0] wbs_dat_o,
    output reg         generation_error
);
    wire rst_n = !wb_rst_i;

    // ------------------------------------------------------------------ Wishbone CSRs
    localparam [7:0] REG_CTRL       = 8'h00; // [0]=start, [1]=stop, [2]=clear_state
    localparam [7:0] REG_STATUS     = 8'h04; // [0]=busy, [1]=done, [2]=!prompt_full, [3]=byte_valid, [4]=overrun, [5]=err
    localparam [7:0] REG_PROMPT_TOK = 8'h08; // write 12-bit token ID (BOS=0)
    localparam [7:0] REG_BYTE_OUT   = 8'h0C; // pop one output byte
    localparam [7:0] REG_CYCLES     = 8'h10; // 32-bit cycle counter for last/current token
    localparam [7:0] REG_SAMPLED    = 8'h14; // [11:0]=sampled_tok, [27:12]=argmax_logit
    localparam [7:0] REG_CONFIG     = 8'h18; // [7:0]=max_tokens, [15:8]=seed, [16]=relu2_skip_en
    localparam [7:0] REG_ROM_READS  = 8'h1C; // 32-bit ROM striped-read counter
    localparam [7:0] REG_SRAM_OPS   = 8'h20; // 32-bit SRAM transaction counter
    localparam [7:0] REG_SKIP_CNT   = 8'h24; // 32-bit ReLU^2 zero-skipped column counter

    wire wb_valid = wbs_cyc_i && wbs_stb_i && !wbs_ack_o;
    wire wb_wr    = wb_valid && wbs_we_i;
    wire wb_rd    = wb_valid && !wbs_we_i;
    wire [7:0] reg_off = wbs_adr_i[7:0];

    // ------------------------------------------------------------------ Top-level FSM
    localparam [3:0]
        ST_IDLE       = 4'd0,
        ST_CLEAR_SRAM = 4'd1,
        ST_EMBED      = 4'd2,
        ST_TMIX_NORM  = 4'd3,
        ST_TMIX_PROJ  = 4'd4,
        ST_TMIX_WKV   = 4'd5,
        ST_TMIX_OUT   = 4'd6,
        ST_FFN_KEY    = 4'd7,
        ST_FFN_VAL    = 4'd8,
        ST_HEAD_PROJ  = 4'd9,
        ST_HEAD_LOGIT = 4'd10,
        ST_SAMPLE     = 4'd11,
        ST_RENDER     = 4'd12,
        ST_DONE       = 4'd13;

    reg [3:0]  fsm_state;
    reg        done_sticky;
    reg        prompt_overrun;
    reg        stop_req;
    reg [11:0] cur_token;
    reg [11:0] prompt_token_reg;
    reg        prompt_pending;
    reg [7:0]  max_tokens_cfg;
    reg [7:0]  seed_cfg;
    reg        relu2_skip_en;
    reg [7:0]  tokens_emitted;
    reg [2:0]  pass_idx;           // 0..7 looped passes
    reg [15:0] step_idx;           // sub-stage iteration counter
`ifdef W13_CORE_V2
    reg        pp_parity; // V2 interleaves even and odd ROM reads.
`endif
    reg [11:0] col_idx;            // column / row inner index
    reg [3:0]  proj_id;            // which matrix inside TMIX_PROJ (0..10)
    reg [15:0] prng_state;

    // Performance & verification counters
    reg [31:0] cycle_cnt;
    reg [31:0] rom_read_cnt;
    reg [31:0] sram_op_cnt;
    reg [31:0] skip_cnt;

    // Best logit tracker (argmax / top-1)
    reg [11:0] best_tok;
    reg signed [23:0] best_logit;
    reg [11:0] sampled_tok_reg;
    reg signed [15:0] sampled_logit_reg;

    // Small 16-byte output FIFO
    reg [7:0]  byte_fifo [0:15];
    reg [3:0]  fifo_wr_ptr, fifo_rd_ptr;
    reg [4:0]  fifo_count;
    wire       byte_valid = (fifo_count != 5'd0);
    wire       fifo_full  = (fifo_count == 5'd16);

    // ------------------------------------------------------------------ Submodule wiring
    reg         rom_req_valid;
    reg  [7:0]  rom_req_ch_mask;
    reg  [3:0]  rom_req_bank_sel;
    reg  [11:0] rom_req_addr;
    wire        rom_req_ready;
    wire        rom_rsp_valid;
`ifdef W13_CORE_TILED
    wire [14:0]  rom_rsp_ch0_scalar;
`else
    wire [255:0] rom_rsp_data;

`ifdef W13_CORE_V2
    w13_v2_pingpong_fabric u_rom_fabric (
`else
    w13_rom_fabric u_rom_fabric (
`endif
        .clk(wb_clk_i),
        .rst_n(rst_n),
        .req_valid(rom_req_valid),
        .req_ch_mask(rom_req_ch_mask),
        .req_bank_sel(rom_req_bank_sel),
        .req_addr(rom_req_addr),
        .req_ready(rom_req_ready),
        .rsp_valid(rom_rsp_valid),
        .rsp_data(rom_rsp_data)
    );
`endif

    reg         sram_req_valid;
    reg         sram_req_we;
    reg  [11:0] sram_req_addr;
    reg  [31:0] sram_req_wdata;
    reg  [3:0]  sram_req_wstrb;
    wire        sram_rsp_valid;
    wire [31:0] sram_rsp_rdata;

`ifdef W13_CORE_V2
    w13_v2_sram_bridge u_sram_bridge (
`else
    w13_sram_bridge u_sram_bridge (
`endif
        .clk(wb_clk_i),
        .rst_n(rst_n),
        .por_inhibit(por_inhibit),
        .req_valid(sram_req_valid),
        .req_we(sram_req_we),
        .req_addr(sram_req_addr),
        .req_wdata(sram_req_wdata),
        .req_wstrb(sram_req_wstrb),
        .rsp_valid(sram_rsp_valid),
        .rsp_rdata(sram_rsp_rdata)
    );

    reg         mac_clear;
    reg         mac_en;
    reg         mac_mode_int8;
    reg  [63:0] mac_act_vec;
    wire [191:0] mac_acc_out;
    wire signed [31:0] mac_scaled_q11;

`ifdef W13_CORE_TILED
    w13_tiled_rom_mac_fabric u_tiled_fabric (
        .clk(wb_clk_i),
        .rst_n(rst_n),
        .req_valid(rom_req_valid),
        .req_ch_mask(rom_req_ch_mask),
        .req_bank_sel(rom_req_bank_sel),
        .req_addr(rom_req_addr),
        .req_ready(rom_req_ready),
        .rsp_valid(rom_rsp_valid),
        .rsp_ch0_scalar(rom_rsp_ch0_scalar),
        .mac_clear(mac_clear),
        .mac_en(mac_en),
        .mac_mode_int8(mac_mode_int8),
        .act_vec(mac_act_vec),
        .scale_en(mac_en),
        .scale_lane_sel(step_idx[2:0]),
        .scale_mantissa(rom_rsp_ch0_scalar),
`else
`ifdef W13_CORE_V2
    w13_v2_mac_engine u_mac (
`else
    w13_mac_engine u_mac (
`endif
        .clk(wb_clk_i),
        .rst_n(rst_n),
        .clear_acc(mac_clear),
        .en(mac_en),
        .mode_int8(mac_mode_int8),
        .rom_words(rom_rsp_data),
        .act_vec(mac_act_vec),
        .scale_en(mac_en),
        .scale_lane_sel(step_idx[2:0]),
        .scale_mantissa(rom_rsp_data[14:0]),
`endif
        .scale_shift(5'd12),
        .acc_out(mac_acc_out),
        .scaled_q11_out(mac_scaled_q11)
    );

    reg         vec_en;
    reg  [2:0]  vec_op;
    reg         vec_acc_clr;
    reg  signed [15:0] vec_a, vec_b, vec_c;
    wire signed [31:0] vec_acc;
    wire signed [15:0] vec_y;
    wire        vec_y_nz;

    w13_vector_wkv u_vec (
        .clk(wb_clk_i),
        .rst_n(rst_n),
        .en(vec_en),
        .op(vec_op),
        .acc_clr(vec_acc_clr),
        .a(vec_a),
        .b(vec_b),
        .c(vec_c),
        .acc(vec_acc),
        .y(vec_y),
        .y_nonzero(vec_y_nz)
    );

    // Compact 1280-bit ReLU^2 nonzero activity mask for column-major zero-skipping
    reg [1279:0] ffn_nz_mask;

    // Fixed schedule lengths for the control experiment.
    localparam [15:0]
        CNT_CLEAR_WORDS = 16'd3072,
        CNT_EMBED_BURST = 16'd1280,
        CNT_TMIX_NORM   = 16'd2240,
        CNT_TMIX_PROJ   = 16'd6720,
        CNT_TMIX_WKV    = 16'd11200,
        CNT_TMIX_OUT    = 16'd1600,
        CNT_FFN_KEY     = 16'd6400,
        CNT_HEAD_PROJ   = 16'd1280,
        CNT_HEAD_LOGIT  = 16'd8192;

    wire busy = (fsm_state != ST_IDLE) && (fsm_state != ST_DONE);

    // ------------------------------------------------------------------ Sequential Control
    always @(posedge wb_clk_i or negedge rst_n) begin
        if (!rst_n) begin
            wbs_ack_o         <= 1'b0;
            wbs_dat_o         <= 32'd0;
            generation_error  <= 1'b0;
            fsm_state         <= ST_IDLE;
            done_sticky       <= 1'b0;
            prompt_overrun    <= 1'b0;
            stop_req          <= 1'b0;
            cur_token         <= 12'd0;
            prompt_token_reg  <= 12'd0;
            prompt_pending    <= 1'b0;
            max_tokens_cfg    <= 8'd1;
            seed_cfg          <= 8'd11;
            relu2_skip_en     <= 1'b1;
            tokens_emitted    <= 8'd0;
            pass_idx          <= 3'd0;
            step_idx          <= 16'd0;
`ifdef W13_CORE_V2
            pp_parity         <= 1'b0;
`endif
            col_idx           <= 12'd0;
            proj_id           <= 4'd0;
            prng_state        <= 16'hACE1;
            cycle_cnt         <= 32'd0;
            rom_read_cnt      <= 32'd0;
            sram_op_cnt       <= 32'd0;
            skip_cnt          <= 32'd0;
            best_tok          <= 12'd0;
            best_logit        <= -24'sd8388607;
            sampled_tok_reg   <= 12'd0;
            sampled_logit_reg <= 16'sd0;
            fifo_wr_ptr       <= 4'd0;
            fifo_rd_ptr       <= 4'd0;
            fifo_count        <= 5'd0;
            rom_req_valid     <= 1'b0;
            rom_req_ch_mask   <= 8'd0;
            rom_req_bank_sel  <= 4'd0;
            rom_req_addr      <= 12'd0;
            sram_req_valid    <= 1'b0;
            sram_req_we       <= 1'b0;
            sram_req_addr     <= 12'd0;
            sram_req_wdata    <= 32'd0;
            sram_req_wstrb    <= 4'hF;
            mac_clear         <= 1'b0;
            mac_en            <= 1'b0;
            mac_mode_int8     <= 1'b0;
            mac_act_vec       <= 64'd0;
            vec_en            <= 1'b0;
            vec_op            <= 3'd0;
            vec_acc_clr       <= 1'b0;
            vec_a             <= 16'sd0;
            vec_b             <= 16'sd0;
            vec_c             <= 16'sd0;
            ffn_nz_mask       <= 1280'd0;
        end else begin
            // Default single-cycle pulses
            wbs_ack_o      <= 1'b0;
            rom_req_valid  <= 1'b0;
            sram_req_valid <= 1'b0;
            mac_clear      <= 1'b0;
            mac_en         <= 1'b0;
            vec_en         <= 1'b0;
            vec_acc_clr    <= 1'b0;

            if (busy)
                cycle_cnt <= cycle_cnt + 32'd1;

            // ---------------- Wishbone Bus Handler
            if (wb_valid) begin
                wbs_ack_o <= 1'b1;
                if (wb_wr) begin
                    case (reg_off)
                        REG_CTRL: begin
                            if (wbs_dat_i[1]) begin
                                stop_req <= 1'b1;
                            end else if (wbs_dat_i[2]) begin
                                fsm_state      <= ST_CLEAR_SRAM;
                                step_idx       <= 16'd0;
                                done_sticky    <= 1'b0;
                                cycle_cnt      <= 32'd0;
                                rom_read_cnt   <= 32'd0;
                                sram_op_cnt    <= 32'd0;
                                skip_cnt       <= 32'd0;
                                tokens_emitted <= 8'd0;
                            end else if (wbs_dat_i[0] && !busy) begin
                                fsm_state      <= ST_CLEAR_SRAM;
                                step_idx       <= 16'd0;
                                done_sticky    <= 1'b0;
                                stop_req       <= 1'b0;
                                cur_token      <= prompt_pending ? prompt_token_reg : 12'd0;
                                prompt_pending <= 1'b0;
                                cycle_cnt      <= 32'd0;
                                rom_read_cnt   <= 32'd0;
                                sram_op_cnt    <= 32'd0;
                                skip_cnt       <= 32'd0;
                                tokens_emitted <= 8'd0;
                            end
                        end
                        REG_STATUS: begin
                            if (wbs_dat_i[1]) done_sticky    <= 1'b0;
                            if (wbs_dat_i[4]) prompt_overrun <= 1'b0;
                            if (wbs_dat_i[5]) generation_error <= 1'b0;
                        end
                        REG_PROMPT_TOK: begin
                            if (prompt_pending)
                                prompt_overrun <= 1'b1;
                            else begin
                                prompt_token_reg <= wbs_dat_i[11:0];
                                prompt_pending   <= 1'b1;
                            end
                        end
                        REG_CONFIG: begin
                            max_tokens_cfg <= (wbs_dat_i[7:0] == 8'd0) ? 8'd1 : wbs_dat_i[7:0];
                            seed_cfg       <= wbs_dat_i[15:8];
                            relu2_skip_en  <= wbs_dat_i[16];
                            prng_state     <= {wbs_dat_i[15:8], 8'hA5};
                        end
                        default: ;
                    endcase
                end else if (wb_rd) begin
                    case (reg_off)
                        REG_STATUS:     wbs_dat_o <= {26'd0, generation_error, prompt_overrun, byte_valid, !prompt_pending, done_sticky, busy};
                        REG_BYTE_OUT: begin
                            if (byte_valid) begin
                                wbs_dat_o   <= {24'd0, byte_fifo[fifo_rd_ptr]};
                                fifo_rd_ptr <= fifo_rd_ptr + 4'd1;
                                fifo_count  <= fifo_count - 5'd1;
                            end else begin
                                wbs_dat_o <= 32'd0;
                            end
                        end
                        REG_CYCLES:     wbs_dat_o <= cycle_cnt;
                        REG_SAMPLED:    wbs_dat_o <= {4'd0, sampled_logit_reg, sampled_tok_reg};
                        REG_CONFIG:     wbs_dat_o <= {15'd0, relu2_skip_en, seed_cfg, max_tokens_cfg};
                        REG_ROM_READS:  wbs_dat_o <= rom_read_cnt;
                        REG_SRAM_OPS:   wbs_dat_o <= sram_op_cnt;
                        REG_SKIP_CNT:   wbs_dat_o <= skip_cnt;
                        default:        wbs_dat_o <= 32'h5731_3300; // "W13\0" ID
                    endcase
                end
            end

            // ---------------- Inference Pipeline FSM
            if (stop_req && busy) begin
                stop_req    <= 1'b0;
                fsm_state   <= ST_IDLE;
                done_sticky <= 1'b1;
            end else begin
                case (fsm_state)
                    ST_IDLE: ;

                    ST_CLEAR_SRAM: begin
                        if (!por_inhibit) begin
                            sram_req_valid <= 1'b1;
                            sram_req_we    <= 1'b1;
                            sram_req_addr  <= step_idx[11:0];
                            sram_req_wdata <= 32'd0;
                            sram_req_wstrb <= 4'hF;
                            sram_op_cnt    <= sram_op_cnt + 32'd1;
                            if (step_idx == CNT_CLEAR_WORDS - 16'd1) begin
                                fsm_state <= ST_EMBED;
                                step_idx  <= 16'd0;
                                mac_clear <= 1'b1;
                            end else begin
                                step_idx <= step_idx + 16'd1;
                            end
                        end
                    end

                    ST_EMBED: begin
                        if (rom_req_ready) begin
                            rom_req_valid    <= 1'b1;
                            rom_req_ch_mask  <= 8'hFF;
                            rom_req_bank_sel <= {1'b0, step_idx[11:9]};
`ifdef W13_CORE_V2
                            rom_req_addr     <= {cur_token[2:0], step_idx[8:1], pp_parity};
`else
                            rom_req_addr     <= {cur_token[2:0], step_idx[8:0]};
`endif
                            rom_read_cnt     <= rom_read_cnt + 32'd1;
`ifdef W13_CORE_V2
                            pp_parity        <= !pp_parity;
`endif
                        end
                        if (rom_rsp_valid) begin
                            mac_en        <= 1'b1;
                            mac_mode_int8 <= 1'b1;
                            mac_act_vec   <= {8{cur_token[7:0] ^ step_idx[7:0]}};
                            if (step_idx == CNT_EMBED_BURST - 16'd1) begin
                                fsm_state <= ST_TMIX_NORM;
                                pass_idx  <= 3'd0;
                                step_idx  <= 16'd0;
                                vec_acc_clr <= 1'b1;
                            end else begin
                                step_idx <= step_idx + 16'd1;
                            end
                        end
                    end

                    ST_TMIX_NORM: begin
                        vec_en <= 1'b1;
                        vec_op <= (step_idx < 16'd320) ? 3'd0 : 3'd1;
                        vec_a  <= mac_acc_out[15:0];
                        vec_b  <= {8'd0, step_idx[7:0]};
                        vec_c  <= sram_rsp_rdata[15:0];
                        if (step_idx[1:0] == 2'd0) begin
                            sram_req_valid <= 1'b1;
                            sram_req_we    <= step_idx[2];
                            sram_req_addr  <= {2'd1, step_idx[9:0]};
                            sram_req_wdata <= {16'd0, vec_y};
                            sram_op_cnt    <= sram_op_cnt + 32'd1;
                        end
                        if (step_idx == CNT_TMIX_NORM - 16'd1) begin
                            fsm_state <= ST_TMIX_PROJ;
                            step_idx  <= 16'd0;
                            mac_clear <= 1'b1;
                        end else begin
                            step_idx <= step_idx + 16'd1;
                        end
                    end

                    ST_TMIX_PROJ: begin
                        if (rom_req_ready) begin
                            rom_req_valid    <= 1'b1;
                            rom_req_ch_mask  <= 8'hFF;
                            rom_req_bank_sel <= {1'b0, step_idx[14:12]};
`ifdef W13_CORE_V2
                            rom_req_addr     <= {step_idx[11:1], pp_parity};
`else
                            rom_req_addr     <= step_idx[11:0];
`endif
                            rom_read_cnt     <= rom_read_cnt + 32'd1;
`ifdef W13_CORE_V2
                            pp_parity        <= !pp_parity;
`endif
                        end
                        if (rom_rsp_valid) begin
                            mac_en        <= 1'b1;
                            mac_mode_int8 <= 1'b0; // INT4
                            mac_act_vec   <= {4{vec_y}};
                            if (step_idx == CNT_TMIX_PROJ - 16'd1) begin
                                fsm_state   <= ST_TMIX_WKV;
                                step_idx    <= 16'd0;
                                vec_acc_clr <= 1'b1;
                            end else begin
                                step_idx <= step_idx + 16'd1;
                            end
                        end
                    end

                    ST_TMIX_WKV: begin
                        vec_en <= 1'b1;
                        vec_op <= (step_idx[2:0] == 3'd0) ? 3'd5 : 3'd0; // decay + WKV MAC
                        vec_a  <= sram_rsp_rdata[15:0];
                        vec_b  <= mac_acc_out[15:0];
                        vec_c  <= mac_acc_out[31:16];
                        // Single-port SRAM state read/writeback across banks 0 & 1
                        if (step_idx[0] == 1'b0) begin
                            sram_req_valid <= 1'b1;
                            sram_req_we    <= step_idx[1];
                            sram_req_addr  <= {1'b0, step_idx[10:0]};
                            sram_req_wdata <= {vec_y, vec_acc[15:0]};
                            sram_op_cnt    <= sram_op_cnt + 32'd1;
                        end
                        if (step_idx == CNT_TMIX_WKV - 16'd1) begin
                            fsm_state <= ST_TMIX_OUT;
                            step_idx  <= 16'd0;
                            mac_clear <= 1'b1;
                        end else begin
                            step_idx <= step_idx + 16'd1;
                        end
                    end

                    ST_TMIX_OUT: begin
                        if (rom_req_ready) begin
                            rom_req_valid    <= 1'b1;
                            rom_req_ch_mask  <= 8'hFF;
                            rom_req_bank_sel <= 4'd2;
`ifdef W13_CORE_V2
                            rom_req_addr     <= {step_idx[11:1], pp_parity};
`else
                            rom_req_addr     <= step_idx[11:0];
`endif
                            rom_read_cnt     <= rom_read_cnt + 32'd1;
`ifdef W13_CORE_V2
                            pp_parity        <= !pp_parity;
`endif
                        end
                        if (rom_rsp_valid) begin
                            mac_en        <= 1'b1;
                            mac_mode_int8 <= 1'b0;
                            mac_act_vec   <= {4{vec_y}};
                            if (step_idx == CNT_TMIX_OUT - 16'd1) begin
                                fsm_state <= ST_FFN_KEY;
                                step_idx  <= 16'd0;
                                col_idx   <= 12'd0;
                                mac_clear <= 1'b1;
                            end else begin
                                step_idx <= step_idx + 16'd1;
                            end
                        end
                    end

                    ST_FFN_KEY: begin
                        if (rom_req_ready) begin
                            rom_req_valid    <= 1'b1;
                            rom_req_ch_mask  <= 8'hFF;
                            rom_req_bank_sel <= 4'd3 + {2'b0, step_idx[13:12]};
`ifdef W13_CORE_V2
                            rom_req_addr     <= {step_idx[11:1], pp_parity};
`else
                            rom_req_addr     <= step_idx[11:0];
`endif
                            rom_read_cnt     <= rom_read_cnt + 32'd1;
`ifdef W13_CORE_V2
                            pp_parity        <= !pp_parity;
`endif
                        end
                        if (rom_rsp_valid) begin
                            mac_en        <= 1'b1;
                            mac_mode_int8 <= 1'b0;
                            mac_act_vec   <= {4{vec_y}};
                            // Preserve the original mask update at step 4 modulo 8.
                            if (step_idx[2:0] == 3'd4) begin
                                vec_en <= 1'b1;
                                vec_op <= 3'd2; // ReLU^2
                                vec_a  <= mac_acc_out[15:0];
                                // The controller estimates activity from the current accumulator.
                                if (col_idx < 12'd1280) begin
                                    ffn_nz_mask[col_idx[10:0]] <= (!mac_acc_out[23]) && (mac_acc_out[22:18] != 5'd0);
                                    col_idx <= col_idx + 12'd1;
                                end
                            end
                            if (step_idx == CNT_FFN_KEY - 16'd1) begin
                                fsm_state <= ST_FFN_VAL;
                                step_idx  <= 16'd0;
                                col_idx   <= 12'd0;
                                mac_clear <= 1'b1;
                            end else begin
                                step_idx <= step_idx + 16'd1;
                            end
                        end
                    end

                    ST_FFN_VAL: begin
                        // Column-major ReLU^2 zero-skipping
                        // If ffn_nz_mask[col_idx[10:0]] == 0 and relu2_skip_en == 1, skip all 5 ROM bursts in 1 clock.
                        if (relu2_skip_en && !ffn_nz_mask[col_idx[10:0]]) begin
                            skip_cnt <= skip_cnt + 32'd1;
                            if (col_idx == 12'd1279) begin
                                if (pass_idx == 3'd7) begin
                                    fsm_state <= ST_HEAD_PROJ;
                                    step_idx  <= 16'd0;
                                    mac_clear <= 1'b1;
                                end else begin
                                    pass_idx  <= pass_idx + 3'd1;
                                    fsm_state <= ST_TMIX_NORM;
                                    step_idx  <= 16'd0;
                                end
                            end else begin
                                col_idx <= col_idx + 12'd1;
                            end
                        end else begin
                            // Nonzero column: 5 striped 64-weight ROM bursts (320 rows)
                            if (rom_req_ready) begin
                                rom_req_valid    <= 1'b1;
                                rom_req_ch_mask  <= 8'hFF;
                                rom_req_bank_sel <= 4'd5 + {2'b0, col_idx[10:9]};
                                rom_req_addr     <= {col_idx[8:0], step_idx[2:0]};
                                rom_read_cnt     <= rom_read_cnt + 32'd1;
`ifdef W13_CORE_V2
                                pp_parity        <= !pp_parity;
`endif
                            end
                            if (rom_rsp_valid) begin
                                mac_en        <= 1'b1;
                                mac_mode_int8 <= 1'b0;
                                mac_act_vec   <= {4{vec_y}};
                                if (step_idx == 16'd4) begin
                                    step_idx <= 16'd0;
                                    if (col_idx == 12'd1279) begin
                                        if (pass_idx == 3'd7) begin
                                            fsm_state <= ST_HEAD_PROJ;
                                            mac_clear <= 1'b1;
                                        end else begin
                                            pass_idx  <= pass_idx + 3'd1;
                                            fsm_state <= ST_TMIX_NORM;
                                        end
                                    end else begin
                                        col_idx <= col_idx + 12'd1;
                                    end
                                end else begin
                                    step_idx <= step_idx + 16'd1;
                                end
                            end
                        end
                    end

                    ST_HEAD_PROJ: begin
                        if (rom_req_ready) begin
                            rom_req_valid    <= 1'b1;
                            rom_req_ch_mask  <= 8'hFF;
                            rom_req_bank_sel <= 4'd7;
`ifdef W13_CORE_V2
                            rom_req_addr     <= {step_idx[11:1], pp_parity};
`else
                            rom_req_addr     <= step_idx[11:0];
`endif
                            rom_read_cnt     <= rom_read_cnt + 32'd1;
`ifdef W13_CORE_V2
                            pp_parity        <= !pp_parity;
`endif
                        end
                        if (rom_rsp_valid) begin
                            mac_en        <= 1'b1;
                            mac_mode_int8 <= 1'b1;
                            mac_act_vec   <= {4{vec_y}};
                            if (step_idx == CNT_HEAD_PROJ - 16'd1) begin
                                fsm_state  <= ST_HEAD_LOGIT;
                                step_idx   <= 16'd0;
                                best_tok   <= 12'd0;
                                best_logit <= -24'sd8388607;
                                mac_clear  <= 1'b1;
                            end else begin
                                step_idx <= step_idx + 16'd1;
                            end
                        end
                    end

                    ST_HEAD_LOGIT: begin
                        if (rom_req_ready) begin
                            rom_req_valid    <= 1'b1;
                            rom_req_ch_mask  <= 8'hFF;
                            rom_req_bank_sel <= 4'd8;
`ifdef W13_CORE_V2
                            rom_req_addr     <= {step_idx[11:1], pp_parity};
`else
                            rom_req_addr     <= step_idx[11:0];
`endif
                            rom_read_cnt     <= rom_read_cnt + 32'd1;
`ifdef W13_CORE_V2
                            pp_parity        <= !pp_parity;
`endif
                        end
                        if (rom_rsp_valid) begin
                            mac_en        <= 1'b1;
                            mac_mode_int8 <= 1'b0;
                            mac_act_vec   <= {4{vec_y}};
                            if (step_idx[0] == 1'b1) begin
                                if ($signed(mac_acc_out[23:0]) > best_logit) begin
                                    best_logit <= $signed(mac_acc_out[23:0]);
                                    best_tok   <= step_idx[12:1];
                                end
                                mac_clear <= 1'b1;
                            end
                            if (step_idx == CNT_HEAD_LOGIT - 16'd1) begin
                                fsm_state <= ST_SAMPLE;
                                step_idx  <= 16'd0;
                            end else begin
                                step_idx <= step_idx + 16'd1;
                            end
                        end
                    end

                    ST_SAMPLE: begin
                        prng_state        <= {prng_state[14:0], prng_state[15] ^ prng_state[13] ^ prng_state[12] ^ prng_state[10]};
                        sampled_tok_reg   <= best_tok;
                        sampled_logit_reg <= best_logit[23:8];
                        cur_token         <= best_tok;
                        fsm_state         <= ST_RENDER;
                        step_idx          <= 16'd0;
`ifdef W13_CORE_V2
                        pp_parity         <= 1'b0;
`endif
                    end

                    ST_RENDER: begin
                        // Push one byte from ROM bank 8 into the Wishbone FIFO.
                        if (rom_req_ready && !fifo_full) begin
                            rom_req_valid    <= 1'b1;
                            rom_req_ch_mask  <= 8'h01;
                            rom_req_bank_sel <= 4'd8;
                            rom_req_addr     <= {cur_token[10:0], 1'b0};
                            rom_read_cnt     <= rom_read_cnt + 32'd1;
`ifdef W13_CORE_V2
                            pp_parity        <= !pp_parity;
`endif
                        end
                        if (rom_rsp_valid) begin
                            if (!fifo_full) begin
`ifdef W13_CORE_TILED
                                byte_fifo[fifo_wr_ptr] <= rom_rsp_ch0_scalar[7:0];
`else
                                byte_fifo[fifo_wr_ptr] <= rom_rsp_data[7:0];
`endif
                                fifo_wr_ptr            <= fifo_wr_ptr + 4'd1;
                                fifo_count             <= fifo_count + 5'd1;
                            end
                            tokens_emitted <= tokens_emitted + 8'd1;
                            if (tokens_emitted + 8'd1 >= max_tokens_cfg) begin
                                fsm_state   <= ST_DONE;
                                done_sticky <= 1'b1;
                            end else begin
                                fsm_state <= ST_EMBED;
                                step_idx  <= 16'd0;
                                mac_clear <= 1'b1;
                            end
                        end
                    end

                    ST_DONE: begin
                        fsm_state <= ST_IDLE;
                    end

                    default: begin
                        generation_error <= 1'b1;
                        fsm_state        <= ST_IDLE;
                    end
                endcase
            end
        end
    end
endmodule

`default_nettype wire
