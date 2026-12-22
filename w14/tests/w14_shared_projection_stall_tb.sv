module w14_shared_projection_stall_tb;
    logic clk = 0;
    always #5 clk = !clk;
    logic reset = 1;
    logic pair = 0, head_in = 0, head_ready, recurrent_in = 0, recurrent_ready;
    logic head_out, recurrent_out, head_sat, recurrent_sat;
    logic recurrent_result_ready = 0;
    logic signed [23:0] recurrent_dot = 24'sd127;
    logic signed [31:0] head_q16, recurrent_q16;
    int submitted, retired, head_retired;
    bit was_stalled;
    logic [80:0] last_offer;

    w14_int8_shared_projection #(.PAIR_VOCABULARY(1)) dut (
        .clk, .reset,
        .operand_valid(head_in), .operand_ready(head_ready), .operand_last(1'b1),
        .activation(128'h7f), .weight(128'hff),
        .operand_pair(pair), .activation_extra({16{8'h7f}}), .weight_extra({8{8'h87}}),
        .peak_q16(32'h00010000), .row_scale_q24(24'h800000),
        .head_result_valid(head_out), .head_result_ready(1'b1),
        .head_result_q16(head_q16), .head_saturated(head_sat),
        .recurrent_valid(recurrent_in), .recurrent_ready, .recurrent_dot,
        .recurrent_peak_q16(32'h00010000), .recurrent_scale_q24(24'h800000),
        .recurrent_result_valid(recurrent_out), .recurrent_result_ready,
        .recurrent_result_q16(recurrent_q16), .recurrent_saturated(recurrent_sat)
    );

    wire [80:0] offer = {dut.shared.scale.dot_client, dut.shared.scale.dot,
                         dut.shared.scale.peak_q16, dut.shared.scale.row_scale_q24};

    always @(posedge clk) begin
        if (reset) begin
            was_stalled = 0;
            submitted = 0;
            retired = 0;
            head_retired = 0;
        end else begin
            if (was_stalled && (!dut.shared.launch_valid || offer !== last_offer))
                $fatal(1, "stalled scaler offer changed client or payload");
            was_stalled = dut.shared.launch_valid && !dut.shared.launch_ready;
            last_offer = offer;
            if (recurrent_in && recurrent_ready) submitted++;
            if (recurrent_out && recurrent_result_ready) begin
                if (retired >= submitted || recurrent_sat ||
                    recurrent_q16 !== ((retired % 2 == 0) ? 32'sd32768 : -32'sd32768))
                    $fatal(1, "recurrent arithmetic, ownership or order at result %0d", retired);
                retired++;
            end
            if (head_out) begin
                if (head_sat || head_q16 !== (pair ? -32'sd294912 : -32'sd32768)) $fatal(1, "head arithmetic");
                head_retired++;
            end
        end
    end

    initial begin
        repeat (3) @(negedge clk);
        reset = 0;
        recurrent_in = 1;
        while (submitted < 16) begin
            @(negedge clk);
            recurrent_dot = (submitted % 2 == 0) ? 24'sd127 : -24'sd127;
        end
        repeat (40) @(negedge clk);
        if (!was_stalled || !dut.shared.choose_recurrent || dut.head_valid)
            $fatal(1, "did not reach a blocked recurrent offer");
        head_in = 1;
        do @(posedge clk); while (!head_ready);
        @(negedge clk);
        head_in = 0;
        repeat (8) @(negedge clk);
        if (!dut.head_valid) $fatal(1, "head did not reach arbitration");

        recurrent_result_ready = 1;
        while (submitted < 18) begin
            @(negedge clk);
            recurrent_dot = (submitted % 2 == 0) ? 24'sd127 : -24'sd127;
        end
        recurrent_in = 0;
        while (retired != 18 || head_retired != 1) @(negedge clk);
        repeat (10) @(negedge clk);
        if (head_retired != 1 || retired != 18) $fatal(1, "unexpected extra results");

        reset = 1;
        repeat (2) @(negedge clk);
        reset = 0;
        recurrent_in = 1;
        recurrent_result_ready = 0;
        while (!was_stalled) begin
            @(negedge clk);
            recurrent_dot = (submitted % 2 == 0) ? 24'sd127 : -24'sd127;
        end
        reset = 1;
        recurrent_in = 0;
        repeat (2) @(negedge clk);
        reset = 0;
        recurrent_result_ready = 1;
        repeat (40) @(negedge clk);
        if (retired != 0 || head_retired != 0 || dut.shared.launch_valid)
            $fatal(1, "stale offer or result after reset");

        // Extra lanes contribute 8 * 127 * (-8 + 7) when paired.
        pair = 1;
        head_in = 1;
        do @(posedge clk); while (!head_ready);
        @(negedge clk);
        head_in = 0;
        while (head_retired == 0) @(negedge clk);
        repeat (10) @(negedge clk);
        if (head_retired != 1 || retired != 0) $fatal(1, "wrong post-reset retirements");
        $display("PASS stalled scaler offer, 19 exact results, reset recovery, and a paired INT4 head");
        $finish;
    end

    initial begin
        #20000;
        $fatal(1, "watchdog expired");
    end
endmodule
