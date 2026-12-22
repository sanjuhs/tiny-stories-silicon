// iverilog -g2012 -s tb_spi -o /tmp/tb_spi spi_link.v tb_spi.sv && vvp /tmp/tb_spi
module tb_spi;
    reg clk, reset = 1, cs_n = 1, sclk = 0, mosi = 0;
    reg [7:0] tx_data = 0;
    reg tx_valid = 0;
    wire miso, miso_oe, rx_valid, rx_error, tx_ready, data_ready;
    wire [7:0] rx_data;
    spi_link dut(.*);
    initial begin
        clk = 0;
        forever #5 clk = ~clk;
    end

    integer writes, reads, errors;
    reg [7:0] expected;
    always @(posedge clk) begin
        if (reset) begin
            writes <= 0;
            reads <= 0;
            errors <= 0;
        end
        if (rx_valid) begin
            if (rx_data !== expected) $fatal(1, "MOSI got %h expected %h", rx_data, expected);
            writes <= writes + 1;
        end
        if (rx_error) errors <= errors + 1;
        if (tx_ready) begin
            if (!tx_valid || !cs_n || rx_error) $fatal(1, "Invalid TX handshake");
            reads <= reads + 1;
        end
    end

    task automatic select_slave(input bit read_mode);
        if (data_ready !== read_mode || miso_oe) $fatal(1, "Bad idle readiness");
        #2 cs_n = 0;
        repeat (11) @(negedge clk);
        if (data_ready || miso_oe !== read_mode) $fatal(1, "Wrong transfer direction");
    endtask

    task automatic deselect_slave;
        #2 cs_n = 1;
        #1 if (miso_oe) $fatal(1, "MISO still driving after chip deselect");
        repeat (11) @(negedge clk);
    endtask

    // Change MOSI on falling edges, sample MISO on rising edges. The pauses
    // exercise both the maximum test frequency and a stalled external clock.
    task automatic transfer(input [7:0] value, input integer count, input bit reading);
        expected = value;
        for (int i = 0; i < count; i++) begin
            mosi = value[7 - i%8];
            repeat (10) @(negedge clk);
            if (i == 4) repeat (23) @(negedge clk);
            #2 sclk = 1;
            if (miso_oe !== reading || data_ready) $fatal(1, "Bad select or direction");
            if (reading && i < 8 && miso !== tx_data[7-i])
                $fatal(1, "Wrong MISO bit %0d for %h", i, tx_data);
            repeat (10) @(negedge clk);
            #2 sclk = 0;
        end
        repeat (11) @(negedge clk);
    endtask

    initial begin
        repeat (5) @(negedge clk);
        reset = 0;
        select_slave(0);
        transfer(8'ha5, 5, 0);
        deselect_slave();
        if (writes != 0 || errors != 1) $fatal(1, "Partial write was not rejected");

        select_slave(0);
        for (int i = 0; i < 132; i++) begin
            transfer(i[7:0] ^ 8'ha5, 8, 0);
            if (writes != i + 1) $fatal(1, "Expected one RX pulse per byte");
        end
        tx_data = 8'h5a;
        tx_valid = 1;
        repeat (20) @(negedge clk);
        if (data_ready || miso_oe) $fatal(1, "Response began inside write selection");
        deselect_slave();
        if (errors != 1 || reads != 0) $fatal(1, "Write consumed a response");

        select_slave(1);
        transfer(0, 7, 1);
        deselect_slave();
        select_slave(1);
        transfer(0, 24, 1);
        deselect_slave();
        if (errors != 3 || reads != 0) $fatal(1, "Malformed read advanced the response");

        for (int i = 0; i < 256; i++) begin
            if (i == 12) begin
                tx_valid = 0;
                repeat (60) @(negedge clk);
                if (data_ready || reads != i) $fatal(1, "False ready during producer stall");
                tx_valid = 1;
            end
            tx_data = i[7:0] ^ 8'h5a;
            repeat (37) @(negedge clk);
            if (reads != i) $fatal(1, "TX advanced while stalled");
            select_slave(1);
            transfer(8'hff, 8, 1);
            if (reads != i) $fatal(1, "TX advanced before deselect");
            deselect_slave();
            if (reads != i + 1) $fatal(1, "Expected one TX pulse per byte");
        end
        tx_valid = 0;
        repeat (10) @(negedge clk);
        if (data_ready || errors != 3 || writes != 132) $fatal(1, "Spurious SPI transfer");
        $display("PASS SPI 132-byte write, 256 reads, stalled clocks, partial and overlong transfers");
        $finish;
    end
endmodule
