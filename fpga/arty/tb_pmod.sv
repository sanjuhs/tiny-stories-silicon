// Test the same 132-byte input and 16,387-byte result at the board pins.
// Only this bench reads the expected result. Both tops read just their ROMs.
module tb_pmod;
    bit clk, btn0 = 1;
    always #5 clk = !clk;
    reg [7:0] request[0:131], expected[0:16386];
    reg [7:0] result;
    bit sclk, cs_n = 1, mosi;
    wire miso, spi_ready, i2c_ready;
    wire [3:0] spi_led, i2c_led;
    arty_spi spi(clk, btn0, sclk, cs_n, mosi, miso, spi_ready, spi_led);
    tri1 scl, sda;
    bit drive_scl, drive_sda;
    assign scl = drive_scl ? 1'b0 : 1'bz;
    assign sda = drive_sda ? 1'b0 : 1'bz;
    arty_i2c i2c(clk, btn0, scl, sda, i2c_ready, i2c_led);
    task automatic wait_clocks(input int n);
        repeat(n) @(negedge clk);
    endtask
    task automatic spi_xfer(input logic [7:0] value);
        for (int k=7; k>=0; k--) begin
            mosi = value[k];
            wait_clocks(10);
            sclk = 1;
            result[k] = miso;
            wait_clocks(10);
            sclk = 0;
        end
    endtask

    task automatic start_i2c(input bit reading);
        drive_sda = 1;
        wait_clocks(500);
        drive_scl = 1;
        write_i2c({7'h42,reading});
    endtask
    task automatic stop_i2c();
        wait_clocks(100);
        drive_sda = 1;
        wait_clocks(400);
        drive_scl = 0;
        wait_clocks(500);
        drive_sda = 0;
        wait_clocks(500);
    endtask
    task automatic i2c_cycle(input bit pull_down, output bit sampled);
        wait_clocks(100);
        drive_sda = pull_down;
        wait_clocks(400);
        drive_scl = 0;
        wait_clocks(1);
        while (!scl) wait_clocks(1);
        wait_clocks(249);
        sampled = sda;
        wait_clocks(250);
        drive_scl = 1;
    endtask
    task automatic write_i2c(input logic [7:0] b);
        bit sample_pin;
        for (int k=7; k>=0; k--) i2c_cycle(!b[k],sample_pin);
        i2c_cycle(0,sample_pin);
        if (sample_pin) $fatal(1,"I2C NACK sending %02x",b);
    endtask
    task automatic read_i2c(input bit more);
        bit sample_pin;
        for (int k=7; k>=0; k--) begin
            i2c_cycle(0,sample_pin);
            result[k] = sample_pin;
        end
        i2c_cycle(more,sample_pin);
    endtask

    initial #1900000000 $fatal(1,"Pmod bus timeout");
    initial begin
        $readmemh("request.hex",request);
        $readmemh("expected.hex",expected);
        wait_clocks(10);
        btn0 = 0;
        wait_clocks(20);
        cs_n = 0;
        wait_clocks(10);
        foreach (request[i]) spi_xfer(request[i]);
        wait_clocks(10);
        cs_n = 1;
        wait_clocks(10);
        foreach (expected[i]) begin
            while (!spi_ready) wait_clocks(1);
            cs_n = 0;
            wait_clocks(10);
            spi_xfer(0);
            wait_clocks(10);
            cs_n = 1;
            wait_clocks(10);
            if (result !== expected[i]) $fatal(1,"SPI byte %d got %02x want %02x",i,result,expected[i]);
        end
        if (spi_led !== 5) $fatal(1,"bad SPI status");
        $display("PASS 5 MHz SPI mode 0, 4096/4096 scores and frame including checksum");

        start_i2c(0);
        foreach (request[i]) write_i2c(request[i]);
        stop_i2c();
        foreach (expected[i]) begin
            if (i%32 == 0) begin
                while (!i2c_ready) wait_clocks(1);
                start_i2c(1);
            end
            read_i2c(i%32 != 31 && i != 16386);
            if (result !== expected[i]) $fatal(1,"I2C byte %d got %02x want %02x",i,result,expected[i]);
            if (i%32 == 31 || i == 16386) stop_i2c();
        end
        if (i2c_led !== 5) $fatal(1,"bad I2C status");
        $display("PASS 100 kHz I2C target 0x42, 513 chunks, 4096/4096 scores and framing");
        $finish;
    end
endmodule
