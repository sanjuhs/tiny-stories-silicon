// W13 custom logic. The F2 shell supplies OCL AXI4-Lite from application BAR0.
// Requires the AWS HDK interfaces and the selected design's cl_id_defines.vh.
`include "cl_id_defines.vh"
module cl_w13 (
    `include "cl_ports.vh"
);
    wire rst_main_n_sync = rst_main_n;
    assign cl_sh_id0 = `CL_SH_ID0;
    assign cl_sh_id1 = `CL_SH_ID1;
    assign cl_sh_status0 = 32'h57313346;
    assign cl_sh_status1 = '0;
    assign cl_sh_status2 = '0;
    assign cl_sh_status_vled = '0;

    `include "unused_ddr_template.inc"
    `include "unused_apppf_irq_template.inc"
    `include "unused_cl_sda_template.inc"
    `include "unused_dma_pcis_template.inc"
    `include "unused_pcim_template.inc"
    `include "unused_flr_template.inc"

    // No debug core, HBM, or auxiliary physical PCIe ports in this design.
    assign tdo = 1'b0;
    assign {hbm_apb_paddr_0, hbm_apb_pprot_0, hbm_apb_psel_0, hbm_apb_penable_0,
            hbm_apb_pwrite_0, hbm_apb_pwdata_0, hbm_apb_pstrb_0, hbm_apb_pready_0,
            hbm_apb_prdata_0, hbm_apb_pslverr_0} = '0;
    assign {hbm_apb_paddr_1, hbm_apb_pprot_1, hbm_apb_psel_1, hbm_apb_penable_1,
            hbm_apb_pwrite_1, hbm_apb_pwdata_1, hbm_apb_pstrb_1, hbm_apb_pready_1,
            hbm_apb_prdata_1, hbm_apb_pslverr_1} = '0;
    assign {PCIE_EP_TXP, PCIE_EP_TXN, PCIE_RP_TXP, PCIE_RP_TXN, PCIE_RP_PERSTN} = '0;

    // The HDK also has a port named "reset" for virtual JTAG. Do not use it.
    vocab_ocl regs(.clk(clk_main_a0), .reset(!rst_main_n_sync), .*);
endmodule
