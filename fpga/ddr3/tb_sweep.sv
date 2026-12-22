`timescale 1ns/1ps
// AXI slave model only. No vendor controller, DRAM model or PHY.
module tb_sweep #(parameter BITS = 8);
    localparam LINES = 1 << BITS;
    bit clk, reset, calibrated, awready, wready, bvalid, arready, rvalid, rlast;
    bit [3:0] bid, rid;
    bit [1:0] bresp, rresp;
    reg [127:0] rdata, ram [0:LINES-1];
    wire [27:0] address;
    wire [127:0] wdata;
    wire awvalid, wvalid, bready, arvalid, rready, passed, failed;
    memory_sweep #(.INDEX_BITS(BITS), .TIMEOUT_BITS(6)) dut (.*);

    task tick;
        #1 clk = 1;
        #1 clk = 0;
    endtask

    task initialize;
        reset = 1; calibrated = 0;
        awready = 0; wready = 0; bvalid = 0; arready = 0; rvalid = 0;
        bid = 0; rid = 0; bresp = 0; rresp = 0; rlast = 1;
        tick();
        reset = 0;
        repeat (17) begin
            tick();
            if ({awvalid,wvalid,bready,arvalid,rready,passed,failed} !== 0)
                $fatal(1, "traffic or result before calibration");
        end
        calibrated = 1;
        tick();
    endtask

    task fill(input bit invert);
        reg [127:0] expected;
        reg [31:0] tag;
        bit got_addr, got_data;
        for (integer i = 0; i < LINES; i++) begin
            got_addr = 0; got_data = 0;
            tag = i * 16;
            expected = {tag, ~tag, tag ^ 32'ha55a3cc3, tag ^ 32'h69c3965a};
            if (invert) expected = ~expected;
            for (integer delay = 0; !got_addr || !got_data; delay++) begin
                if ({awvalid,wvalid} !== {!got_addr,!got_data} || bready || arvalid)
                    $fatal(1, "lost or duplicate channel at write %d", i);
                if (awvalid && address !== tag[27:0]) $fatal(1, "write address");
                if (wvalid && wdata !== expected) $fatal(1, "write data");
                // Include simultaneous acceptance, AW first and W first.
                awready = delay >= (i % 3);
                wready  = delay >= ((i / 3) % 3);
                if (awvalid && awready) got_addr = 1;
                if (wvalid && wready) begin got_data = 1; ram[i] = wdata; end
                tick();
            end
            awready = 0; wready = 0;
            repeat (i % 4) begin
                if (!bready || arvalid || awvalid || wvalid) $fatal(1, "B stall");
                tick();
            end
            if (!bready) $fatal(1, "write response blocked");
            bvalid = 1; tick(); bvalid = 0;
        end
    endtask

    task read_line(input integer i, input bit corrupt);
        repeat (1 + i % 5) begin
            if (!arvalid || address !== i * 16 || awvalid || wvalid)
                $fatal(1, "bad read address or stability");
            tick();
        end
        arready = 1; tick(); arready = 0;
        repeat (i % 7) begin
            if (!rready || arvalid || awvalid || wvalid) $fatal(1, "R stall");
            tick();
        end
        if (!rready || passed) $fatal(1, "read response blocked or early pass");
        rdata = ram[i] ^ {127'b0,corrupt};
        rvalid = 1; tick(); rvalid = 0;
    endtask

    task expect_error;
        if (!failed || passed) $fatal(1, "missed injected fault");
        tick();
        if (!failed || passed) $fatal(1, "error must stick until reset");
    endtask

    initial begin
        initialize();
        for (int pass = 0; pass < 2; pass++) begin
            fill(pass != 0);
            for (int line = 0; line < LINES; line++) read_line(line, 0);
        end
        repeat (6) begin
            tick();
            if (!passed || failed || awvalid || wvalid || arvalid)
                $fatal(1, "expected persistent success");
        end
        $display("PASS %0d bytes x 2 patterns, calibration, AW/W reordering, AXI stalls", LINES*16);
        initialize(); repeat (70) tick(); expect_error();
        initialize(); calibrated = 0; tick(); expect_error();
        initialize(); awready = 1; tick(); // Reset between AW and W.
        initialize();
        awready = 1; wready = 1; tick();
        bvalid = 1; bresp = 2; tick(); expect_error();
        initialize(); fill(0); read_line(0, 1); expect_error();
        initialize(); fill(0); rresp = 2; read_line(0, 0); expect_error();
        initialize(); fill(0); rlast = 0; read_line(0, 0); expect_error();
        initialize(); fill(0); rid = 3; read_line(0, 0); expect_error();
        $display("PASS timeout, calibration loss, reset, write error, corruption, read error, RLAST and RID");
        $finish;
    end
endmodule
