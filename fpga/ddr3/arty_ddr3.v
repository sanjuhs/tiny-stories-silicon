`default_nettype none
// Arty A7-100T Rev E.0. The MIG IP and its DDR pin constraints come from
// Digilent's unmodified board preset. Only the sweep runs in the UI domain.
module arty_ddr3 (
    input  wire clk100, btn0,
    output wire [3:0] led,
    inout  wire [15:0] ddr3_dq,
    inout  wire [1:0] ddr3_dqs_n, ddr3_dqs_p,
    output wire [13:0] ddr3_addr,
    output wire [2:0] ddr3_ba,
    output wire ddr3_ras_n, ddr3_cas_n, ddr3_we_n, ddr3_reset_n,
    output wire [0:0] ddr3_ck_p, ddr3_ck_n, ddr3_cke, ddr3_cs_n, ddr3_odt,
    output wire [1:0] ddr3_dm
);
    // 100 MHz -> 1 GHz VCO -> 166.667 MHz system and 200 MHz IDELAY reference.
    wire fb, fbo, sys_raw, ref_raw, sys_clk, ref_clk, locked;
    MMCME2_BASE #(
        .CLKIN1_PERIOD(10.0), .DIVCLK_DIVIDE(1), .CLKFBOUT_MULT_F(10.0),
        .CLKOUT0_DIVIDE_F(6.0), .CLKOUT1_DIVIDE(5)
    ) clocks (
        .CLKIN1(clk100), .CLKFBIN(fb), .CLKFBOUT(fbo), .PWRDWN(1'b0), .RST(1'b0),
        .CLKOUT0(sys_raw), .CLKOUT1(ref_raw), .LOCKED(locked)
    );
    BUFG feedback_buf (.I(fbo), .O(fb));
    BUFG system_buf (.I(sys_raw), .O(sys_clk));
    BUFG reference_buf (.I(ref_raw), .O(ref_clk));

    // The preset uses active-low sys_rst. Release only after stable clocks.
    wire reset_req = btn0 || !locked;
    (* ASYNC_REG = "TRUE" *) reg [15:0] release_pipe = 0;
    always @(posedge sys_clk or posedge reset_req)
        if (reset_req) release_pipe <= 0;
        else release_pipe <= {release_pipe[14:0], 1'b1};

    wire ui_clk, ui_reset, calibrated, passed, failed;
    reg aresetn = 0;
    always @(posedge ui_clk) aresetn <= !ui_reset;
    assign led = {failed, passed, calibrated, locked};

    wire [27:0] address;
    wire [127:0] wdata, rdata;
    wire [3:0] bid, rid;
    wire [1:0] bresp, rresp;
    wire awvalid, awready, wvalid, wready, bvalid, bready;
    wire arvalid, arready, rvalid, rready, rlast;
    memory_sweep sweep (
        .clk(ui_clk), .reset(!aresetn), .calibrated(calibrated),
        .address(address), .awvalid(awvalid), .awready(awready),
        .wdata(wdata), .wvalid(wvalid), .wready(wready),
        .bid(bid), .bresp(bresp), .bvalid(bvalid), .bready(bready),
        .arvalid(arvalid), .arready(arready),
        .rid(rid), .rdata(rdata), .rresp(rresp), .rlast(rlast),
        .rvalid(rvalid), .rready(rready), .passed(passed), .failed(failed)
    );

    design_1_mig_7series_0_0 controller (
        .sys_clk_i(sys_clk), .clk_ref_i(ref_clk), .sys_rst(release_pipe[15]),
        .ui_clk(ui_clk), .ui_clk_sync_rst(ui_reset), .aresetn(aresetn),
        .init_calib_complete(calibrated),
        .app_sr_req(1'b0), .app_ref_req(1'b0), .app_zq_req(1'b0),
        .ddr3_dq(ddr3_dq), .ddr3_dqs_n(ddr3_dqs_n), .ddr3_dqs_p(ddr3_dqs_p),
        .ddr3_addr(ddr3_addr), .ddr3_ba(ddr3_ba), .ddr3_ras_n(ddr3_ras_n),
        .ddr3_cas_n(ddr3_cas_n), .ddr3_we_n(ddr3_we_n), .ddr3_reset_n(ddr3_reset_n),
        .ddr3_ck_n(ddr3_ck_n), .ddr3_ck_p(ddr3_ck_p), .ddr3_cke(ddr3_cke),
        .ddr3_cs_n(ddr3_cs_n), .ddr3_dm(ddr3_dm), .ddr3_odt(ddr3_odt),
        // 16-byte aligned, INCR, one beat per request, no narrow transfers.
        .s_axi_awid(4'd0), .s_axi_awaddr(address), .s_axi_awlen(8'd0),
        .s_axi_awsize(3'd4), .s_axi_awburst(2'b01), .s_axi_awlock(1'b0),
        .s_axi_awcache(4'd0), .s_axi_awprot(3'd0),
        .s_axi_awvalid(awvalid), .s_axi_awready(awready),
        .s_axi_wdata(wdata), .s_axi_wstrb(16'hffff), .s_axi_wlast(1'b1),
        .s_axi_wvalid(wvalid), .s_axi_wready(wready),
        .s_axi_bid(bid), .s_axi_bresp(bresp), .s_axi_bvalid(bvalid), .s_axi_bready(bready),
        .s_axi_arid(4'd0), .s_axi_araddr(address), .s_axi_arlen(8'd0),
        .s_axi_arsize(3'd4), .s_axi_arburst(2'b01), .s_axi_arlock(1'b0),
        .s_axi_arcache(4'd0), .s_axi_arprot(3'd0),
        .s_axi_arvalid(arvalid), .s_axi_arready(arready),
        .s_axi_rid(rid), .s_axi_rdata(rdata), .s_axi_rresp(rresp),
        .s_axi_rlast(rlast), .s_axi_rvalid(rvalid), .s_axi_rready(rready)
    );
endmodule
`default_nettype wire
