// Two byte periods of silence make the exact timeout boundary easy to drive.
module tb_timeout;
    localparam integer CLKS = 8;
    localparam integer BYTE_CLKS = 10 * CLKS;
    localparam [23:0] LIMIT = 24'(2 * BYTE_CLKS);
    reg clk, btn0 = 1, rx = 1;
    wire [3:0] led;
    wire tx, valid, error;
    wire [7:0] data;
    arty_top #(.CLKS(CLKS), .IDLE_CLKS(LIMIT)) dut(clk, btn0, rx, tx, led);
    uart_rx #(.CLKS(CLKS)) monitor(clk, btn0, tx, data, valid, error);
    initial begin
        clk = 0;
        forever #1 clk = ~clk;
    end
    initial #16000000 $fatal(1, "UART reply timed out");

    reg saw_boundary;
    always @(posedge clk) begin
        if (btn0) saw_boundary <= 0;
        else if (dut.packet.start && dut.packet.idle == LIMIT - 1'b1) saw_boundary <= 1;
        if (error) $fatal(1, "Bad UART stop bit");
    end

    task automatic send(input [7:0] value);
        reg [9:0] frame;
        frame = {1'b1, value, 1'b0};
        for (int i = 0; i < 10; i++) begin
            rx = frame[i];
            repeat (CLKS) @(negedge clk);
        end
    endtask

    task automatic request(input [7:0] first);
        send(8'ha5);
        send(8'h5a);
        send(0); // No shift. Only the first activation contributes to XOR.
        send(first);
        repeat (127) send(0);
    endtask

    task automatic reply(input [31:0] first_score);
        reg [7:0] checksum;
        checksum = 0;
        for (int i = 0; i < 16387; i++) begin
            do @(negedge clk); while (!valid);
            if (i == 0 && data !== 8'h5a) $fatal(1, "Bad first sync byte");
            if (i == 1 && data !== 8'ha5) $fatal(1, "Bad second sync byte");
            if (i >= 2 && i < 6 && data !== first_score[8*(i-2) +: 8])
                $fatal(1, "Stale or incorrect first score");
            if (i >= 2) checksum = checksum ^ data;
        end
        if (checksum !== 0 || led !== 5) $fatal(1, "Bad reply XOR or status");
    endtask

    initial begin
        repeat (8) @(negedge clk);
        // Known first coefficient, independent of the ROM fixture on disk.
        dut.packet.head.weights[0] = 32'h00000003;
        dut.packet.head.scales[0] = 16'd7;
        btn0 = 0;
        repeat (CLKS) @(negedge clk);

        request(8'h02);
        repeat (2*BYTE_CLKS) @(negedge clk); // No checksum arrived.
        if (led !== 9 || !tx) $fatal(1, "Missing checksum did not time out");

        request(8'h01);
        repeat (BYTE_CLKS) @(negedge clk);
        send(8'h01); // Checksum completes on the final allowed clock.
        if (!saw_boundary || led !== 3) $fatal(1, "Boundary checksum rejected");
        reply(21);

        request(8'hff); // Different input, normal spacing, no intervening reset.
        send(8'hff);
        reply(-21);
        $display("PASS UART timeout, boundary checksum and distinct next projection");
        $finish;
    end
endmodule
