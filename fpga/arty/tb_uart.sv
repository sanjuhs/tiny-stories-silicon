// iverilog -g2012 -s tb_uart -o /tmp/tb_uart uart.v tb_uart.sv && vvp /tmp/tb_uart
module tb_uart;
    wire fast_done, normal_done;
    uart_check #(.CLKS(8))   fast   (fast_done);
    uart_check #(.CLKS(100)) normal (normal_done);

    initial begin
        wait (fast_done && normal_done);
        $finish;
    end
endmodule

module uart_check #(parameter integer CLKS = 100) (output reg done);
    reg clk = 0, reset = 1, loopback = 1, line = 1;
    reg [7:0] send_data = 0;
    reg send_valid = 0;
    wire ready, tx, valid, error;
    wire [7:0] data;
    uart_tx #(.CLKS(CLKS)) sender (clk, reset, send_data, send_valid, ready, tx);
    uart_rx #(.CLKS(CLKS)) receiver (clk, reset, loopback ? tx : line, data, valid, error);

    integer received = 0, errors = 0;
    reg [7:0] expected;
    task automatic tick;
        #1 clk = 1;
        #1 clk = 0;
        if (valid && error) $fatal(1, "valid and framing error together");
        if (valid) begin
            if (data !== expected) $fatal(1, "CLKS=%0d got %h expected %h", CLKS, data, expected);
            received = received + 1;
        end
        if (error) errors = errors + 1;
    endtask

    // Independent transmitter for malformed frames and clock offset tests.
    task automatic drive(input bit level, input integer clocks);
        line = level;
        repeat (clocks) tick();
    endtask
    task automatic inject(input [7:0] value, input bit stop, input integer period);
        expected = value;
        drive(0, period);
        for (int i = 0; i < 8; i++) drive(value[i], period);
        drive(stop, period);
    endtask

    reg [9:0] frame;
    initial begin
        done = 0;
        tick();
        reset = 0;
        tick();
        if (!ready || !tx) $fatal(1, "TX did not idle high");

        // Hold valid through backpressure. Present the following byte as soon
        // as the current one is accepted, then verify every transmitted clock.
        send_valid = 1;
        for (int value = 0; value < 256; value++) begin
            expected = value[7:0];
            frame = {1'b1, expected, 1'b0};
            for (int n = 0; n < 10*CLKS; n++) begin
                tick();
                if (n == 0) send_data = send_data + 1'b1;
                if (tx !== frame[n/CLKS]) $fatal(1, "TX mismatch at clock %0d", n);
                if (ready !== (n == 10*CLKS-1)) $fatal(1, "TX ready timing");
            end
            if (received != value + 1 || errors != 0) $fatal(1, "loopback failed at byte %0d", value);
        end

        // Reset interrupts both ends of a partially transmitted frame.
        repeat (3*CLKS) tick();
        reset = 1;
        tick();
        if (ready || !tx || valid || error) $fatal(1, "mid-frame reset");
        send_valid = 0;
        loopback = 0;
        reset = 0;
        drive(1, CLKS);
        drive(0, CLKS/4);
        drive(1, 11*CLKS);
        if (received != 256 || errors != 0) $fatal(1, "false start");

        inject(8'h55, 0, CLKS);
        drive(0, 12*CLKS);
        if (received != 256 || errors != 1) $fatal(1, "framing error or break");
        drive(1, CLKS);
        inject(8'ha5, 1, CLKS - CLKS/50);
        inject(8'h9e, 1, CLKS + CLKS/50);
        drive(1, CLKS);
        if (received != 258 || errors != 1) $fatal(1, "recovery after break");
        $display("PASS UART CLKS=%0d: 256 contiguous bytes, reset, false start, break, recovery", CLKS);
        done = 1;
    end
endmodule
