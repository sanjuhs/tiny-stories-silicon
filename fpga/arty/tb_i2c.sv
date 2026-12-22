// A controller and a mock byte stream. All bus checks use the shared wires.
module tb_i2c;
    reg clk = 0, reset = 1;
    reg pull_scl = 0, pull_sda = 0;
    wire scl_low, sda_low;
    wire scl = !(pull_scl || scl_low);
    wire sda = !(pull_sda || sda_low);
    wire [7:0] rx_data;
    wire rx_valid, rx_error, tx_ready, data_ready;
    integer sent, received, gap, errors, limit = 0;
    wire tx_valid = sent < limit && gap == 0;
    wire [7:0] tx_data = reply(sent);
    i2c_link dut(.*);

    function automatic [7:0] request(input integer n);
        case (n)
            0: request = 8'ha5;
            1: request = 8'h5a;
            2, 131: request = 16; // XOR of 80..ff is zero
            default: request = n[7:0] + 8'd125;
        endcase
    endfunction
    function automatic [7:0] reply(input integer n);
        case (n)
            0: reply = 8'h5a;
            1: reply = 8'ha5;
            2: reply = 0;
            3: reply = 8'hff;
            default: reply = n[7:0] ^ 8'h9b;
        endcase
    endfunction

    always @(posedge clk) begin
        if (reset) begin
            sent <= 0;
            received <= 0;
            errors <= 0;
            gap <= 0;
        end else begin
            if (rx_valid) begin
                if (received >= 132 || rx_data !== request(received))
                    $fatal(1, "RX byte %0d was %h", received, rx_data);
                received <= received + 1;
            end
            if (rx_error) errors <= errors + 1;
            if (data_ready !== tx_valid) $fatal(1, "Wrong data ready");
            if (gap > 0) gap <= gap - 1;
            if (tx_ready) begin
                if (!tx_valid) $fatal(1, "Popped an unavailable byte");
                sent <= sent + 1;
                if (sent == 1 || sent == 5) gap <= 515;
                if (sent == 9) gap <= 1200;
            end
        end
    end

    integer half_period = 500, stretched = 0;
    task automatic clocks(input integer count);
        repeat (count) begin #1 clk = 1; #1 clk = 0; end
    endtask
    task automatic raise_scl;
        integer wait_clocks;
        pull_scl = 0;
        clocks(1);
        wait_clocks = 0;
        while (!scl) begin
            if (wait_clocks > 2200) $fatal(1, "Stuck SCL");
            wait_clocks++;
            clocks(1);
        end
        if (wait_clocks != 0) stretched++;
    endtask
    // Every bit ends eight clocks into the next low phase.
    task automatic bus_bit(input bit value, output logic sample);
        pull_sda = !value;
        clocks(half_period - 8);
        raise_scl();
        clocks(half_period / 2 - 1);
        sample = sda;
        clocks(half_period / 2);
        if (sda !== sample) $fatal(1, "Data changed while SCL was high");
        pull_scl = 1;
        clocks(8);
    endtask
    task automatic start_bus;
        pull_sda = 0;
        clocks(half_period);
        raise_scl();
        clocks(half_period);
        pull_sda = 1;
        clocks(half_period);
        pull_scl = 1;
        clocks(8);
    endtask
    task automatic stop_bus;
        pull_sda = 1;
        clocks(half_period);
        raise_scl();
        clocks(half_period);
        pull_sda = 0;
        clocks(half_period);
        if (!sda || !scl) $fatal(1, "Bus still driven after STOP");
    endtask
    task automatic send(input [7:0] value, input bit ack);
        logic sample;
        for (int i = 7; i >= 0; i--) begin
            bus_bit(value[i], sample);
            if (sample !== value[i]) $fatal(1, "Target drove data during write");
        end
        bus_bit(1, sample);
        if (sample !== !ack) $fatal(1, "Unexpected ACK/NACK for %h", value);
    endtask
    task automatic receive(input [7:0] expected, input bit ack);
        logic sample;
        for (int i = 7; i >= 0; i--) begin
            bus_bit(1, sample);
            if (sample !== expected[i]) $fatal(1, "Expected %h, bad bit %0d", expected, i);
        end
        bus_bit(!ack, sample);
        if (sample !== !ack) $fatal(1, "Target drove controller ACK");
    endtask

    localparam [7:0] WRITE_ADDRESS = 8'h84;
    logic sampled;
    initial begin
        clocks(10);
        reset = 0;
        start_bus(); send(8'h86, 0); stop_bus();
        start_bus(); send(8'h85, 0); stop_bus();
        start_bus(); send(8'h84, 1);
        for (int i = 0; i < 132; ++i) send(request(i), 1);
        if (received != 132 || errors != 0) $fatal(1, "Bad frame delivery");
        limit = 15;
        start_bus(); send(8'h85, 1); receive(reply(0), 0);
        start_bus(); send(8'h84, 0); stop_bus(); // Do not overwrite the reply.
        start_bus(); send(8'h87, 0); stop_bus();
        if (sent != 1) $fatal(1, "Premature NACK or wrong address consumed a byte");
        start_bus(); send(8'h85, 1);
        for (int i = 1; i < 4; ++i) receive(reply(i), i != 3);
        stop_bus();
        if (stretched != 0 || sent != 4 || errors != 0) $fatal(1, "Unexpected 100 kHz behavior");

        // Accelerate the wire to force a score gap across the controller ACK.
        half_period = 20;
        start_bus(); send(8'h85, 1);
        for (int i = 4; i < 10; ++i) receive(reply(i), i != 9);
        stop_bus();
        if (stretched != 1 || sent != 10) $fatal(1, "Expected one stretched gap");
        start_bus(); send(8'h85, 0); stop_bus();
        if (sent != 10) $fatal(1, "Busy address poll consumed data");
        clocks(1200);
        start_bus(); send(8'h85, 1);
        for (int i = 10; i < 15; ++i) receive(reply(i), i != 14);
        stop_bus();
        start_bus(); send(8'h85, 0); stop_bus();
        if (sent != 15 || errors != 0 || data_ready) $fatal(1, "Bad chunk completion");

        start_bus(); send(8'h84, 1);
        repeat (3) bus_bit(1, sampled);
        stop_bus();
        if (received != 132 || errors != 1) $fatal(1, "Partial byte accepted");
        start_bus();
        for (int i = 7; i >= 0; --i) begin
            bus_bit(WRITE_ADDRESS[i], sampled);
            if (sampled !== WRITE_ADDRESS[i]) $fatal(1, "Invalid address bit");
        end
        if (!sda_low) $fatal(1, "Expected address ACK");
        reset = 1;
        clocks(6);
        if (sda_low || scl_low) $fatal(1, "Reset did not release pins");
        limit = 1;
        reset = 0;
        stop_bus();
        start_bus(); send(8'h85, 1); receive(reply(0), 1); // Illegal extra ACK.
        receive(8'hff, 0); stop_bus();
        if (sent != 1 || errors != 1) $fatal(1, "Missing over-read recovery");
        $display("PASS I2C write, repeated START, chunked reads, busy retry, stretch and recovery");
        $finish;
    end
endmodule
