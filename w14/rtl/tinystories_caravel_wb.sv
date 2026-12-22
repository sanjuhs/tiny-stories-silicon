module tinystories_caravel_wb #(
    parameter logic [31:0] BASE_ADDR = 32'h3000_0000
) (
    input  logic        wb_clk_i,
    input  logic        wb_rst_i,
    input  logic        wbs_cyc_i,
    input  logic        wbs_stb_i,
    input  logic        wbs_we_i,
    input  logic [3:0]  wbs_sel_i,
    input  logic [31:0] wbs_adr_i,
    input  logic [31:0] wbs_dat_i,
    output logic        wbs_ack_o,
    output logic [31:0] wbs_dat_o,

    output logic        engine_start_o,
    output logic        engine_stop_o,
    output logic        engine_reset_o,
    output logic [31:0] engine_seed_o,
    output logic [11:0] engine_prompt_tokens_o,
    input  logic        engine_busy_i,
    input  logic        engine_done_i,
    input  logic        engine_error_i,

    output logic        prompt_valid_o,
    input  logic        prompt_ready_i,
    output logic [11:0] prompt_id_o,
    input  logic        byte_valid_i,
    output logic        byte_ready_o,
    input  logic [7:0]  byte_data_i
);
    localparam logic [31:0] CONTROL = BASE_ADDR;
    localparam logic [31:0] STATUS  = BASE_ADDR + 32'h04;
    localparam logic [31:0] SEED    = BASE_ADDR + 32'h08;
    localparam logic [31:0] PROMPT  = BASE_ADDR + 32'h0c;
    localparam logic [31:0] OUTPUT  = BASE_ADDR + 32'h10;

    logic pending, request, write_beat, read_beat;
    logic control_write, status_write, start_command, stop_command, reset_command, soft_reset;
    logic done_sticky, prompt_overrun;
    logic stream_reset, cancel_prompt;
    logic prompt_full, prompt_pop, prompt_write, prompt_push;
    logic byte_full, byte_pop, byte_push;
    logic [7:0] output_byte;

    assign request = wbs_cyc_i && wbs_stb_i;
    assign wbs_ack_o = request && pending && !wb_rst_i;
    assign write_beat = wbs_ack_o && wbs_we_i;
    assign read_beat = wbs_ack_o && !wbs_we_i;

    assign control_write = write_beat && wbs_adr_i == CONTROL && wbs_sel_i[0];
    assign status_write = write_beat && wbs_adr_i == STATUS && wbs_sel_i[0];
    assign reset_command = control_write && wbs_dat_i[2];
    assign stop_command = control_write && !wbs_dat_i[2] && wbs_dat_i[1];
    assign start_command = control_write && !wbs_dat_i[2] && !wbs_dat_i[1] && wbs_dat_i[0] && !engine_busy_i;
    assign engine_reset_o = wb_rst_i || soft_reset;

    // Suppress data handshakes both on the reset write beat and while the engine sees reset.
    assign stream_reset = engine_reset_o || reset_command;
    assign cancel_prompt = stream_reset || stop_command || (engine_done_i && engine_error_i);
    assign prompt_valid_o = prompt_full && !cancel_prompt;
    assign prompt_pop = prompt_valid_o && prompt_ready_i;
    assign prompt_write = write_beat && wbs_adr_i == PROMPT && (&wbs_sel_i[1:0]);
    assign prompt_push = prompt_write && !cancel_prompt && (!prompt_full || prompt_pop);

    assign byte_pop = read_beat && wbs_adr_i == OUTPUT && wbs_sel_i[0] && byte_full;
    assign byte_ready_o = !stream_reset && (!byte_full || byte_pop);
    assign byte_push = byte_valid_i && byte_ready_o;

    always_comb begin
        wbs_dat_o = 32'd0;
        if (read_beat) begin
            case (wbs_adr_i)
                STATUS: wbs_dat_o[5:0] = {engine_error_i, prompt_overrun, byte_full, !prompt_full,
                                           done_sticky, engine_busy_i};
                SEED: wbs_dat_o = engine_seed_o;
                OUTPUT: if (byte_full) wbs_dat_o[8:0] = {1'b1, output_byte};
                default: begin end
            endcase
        end
    end

    always_ff @(posedge wb_clk_i) begin
        if (wb_rst_i) begin
            pending <= 1'b0;
            engine_start_o <= 1'b0;
            engine_stop_o <= 1'b0;
            soft_reset <= 1'b0;
            engine_seed_o <= 32'd1;
            engine_prompt_tokens_o <= 0;
        end else begin
            // Each Classic transfer uses one wait cycle. Only an acknowledged beat has side effects.
            pending <= request && !pending;
            engine_start_o <= start_command;
            engine_stop_o <= stop_command;
            soft_reset <= reset_command;
            if (start_command)
                engine_prompt_tokens_o <= (&wbs_sel_i[3:2]) ? wbs_dat_i[27:16] : 12'd0;
            if (write_beat && wbs_adr_i == SEED) begin
                for (integer lane = 0; lane < 4; lane = lane + 1) begin
                    if (wbs_sel_i[lane]) engine_seed_o[8 * lane +: 8] <= wbs_dat_i[8 * lane +: 8];
                end
            end
        end

        if (stream_reset) begin
            prompt_full <= 1'b0;
            prompt_id_o <= 12'd0;
            byte_full <= 1'b0;
            output_byte <= 8'd0;
            done_sticky <= 1'b0;
            prompt_overrun <= 1'b0;
        end else begin
            prompt_full <= !cancel_prompt && (prompt_push || (prompt_full && !prompt_pop));
            if (prompt_push) prompt_id_o <= wbs_dat_i[11:0];

            byte_full <= byte_push || (byte_full && !byte_pop);
            if (byte_push) output_byte <= byte_data_i;

            if (start_command) done_sticky <= 1'b0;
            else if (engine_done_i) done_sticky <= 1'b1;
            else if (status_write && wbs_dat_i[1]) done_sticky <= 1'b0;

            if (cancel_prompt) prompt_overrun <= 1'b0;
            else if (prompt_write && !prompt_push) prompt_overrun <= 1'b1;
            else if (status_write && wbs_dat_i[4]) prompt_overrun <= 1'b0;
        end
    end
endmodule
