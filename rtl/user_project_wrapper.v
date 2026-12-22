`default_nettype none

// Caravel-style Wishbone wrapper. All user GPIOs are disabled.
module user_project_wrapper #(
    parameter BITS = 32
) (
    input  wire        wb_clk_i,
    input  wire        wb_rst_i,
    input  wire        wbs_stb_i,
    input  wire        wbs_cyc_i,
    input  wire        wbs_we_i,
    input  wire [3:0]  wbs_sel_i,
    input  wire [31:0] wbs_dat_i,
    input  wire [31:0] wbs_adr_i,
    output wire        wbs_ack_o,
    output wire [31:0] wbs_dat_o,
    input  wire [127:0] la_data_in,
    output wire [127:0] la_data_out,
    input  wire [127:0] la_oenb,
    input  wire [37:0]  io_in,
    output wire [37:0]  io_out,
    output wire [37:0]  io_oeb,
    inout  wire [28:0]  analog_io,
    input  wire        user_clock2,
    output wire [2:0]  user_irq
);
    wire generation_error;

    // Inhibit state memory access through two rising edges after reset.
    (* async_reg = "true" *) reg [1:0] reset_release;
    always @(posedge wb_clk_i or posedge wb_rst_i) begin
        if (wb_rst_i)
            reset_release <= 2'b11;
        else
            reset_release <= {1'b0, reset_release[1]};
    end
    wire por_inhibit = wb_rst_i || reset_release[0];

    assign la_data_out = {127'b0, generation_error};
    assign io_out      = 38'b0;
    assign io_oeb      = {38{1'b1}};
    assign user_irq    = 3'b0;

    w13_inference_core u_w13_core (
        .wb_clk_i(wb_clk_i),
        .wb_rst_i(wb_rst_i),
        .por_inhibit(por_inhibit),
        .wbs_cyc_i(wbs_cyc_i),
        .wbs_stb_i(wbs_stb_i),
        .wbs_we_i(wbs_we_i),
        .wbs_sel_i(wbs_sel_i),
        .wbs_dat_i(wbs_dat_i),
        .wbs_adr_i(wbs_adr_i),
        .wbs_ack_o(wbs_ack_o),
        .wbs_dat_o(wbs_dat_o),
        .generation_error(generation_error)
    );
endmodule

`default_nettype wire
