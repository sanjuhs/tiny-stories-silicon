module w14_x32_recurrent_commands_tb;
    timeunit 1ns;
    timeprecision 1ps;
    logic clk = 0;
    logic [3:0] tested = 0;
    always #5ns clk = !clk;

    for (genvar mode = 0; mode < 4; ++mode) begin : variants
        logic reset = 1;
        logic cancel = 0, start_valid = 0, done_ready = 0;
        logic start_ready, done_valid, done_error, idle;
        logic [1:0] matrix_index;
        logic [31:0] peak_q16;
        logic [1:0] rom_want, rom_credit;
        logic [1:0] rom_start = '0, rom_valid = '0;
        logic [1:0][11:0] rom_address;

        w14_x32_recurrent_ternary #(
            .BANK_BITS(1), .ROWS(8), .COLUMNS(15), .PAYLOAD_BYTE(0), .SCALES_BYTE(512),
            .SECOND_MATRIX(mode == 1 || mode == 3), .SECOND_PAYLOAD_BYTE(1024), .SECOND_SCALES_BYTE(1536),
            .PAYLOAD_CHUNKS(mode == 2 ? 3 : 1), .SECOND_PAYLOAD_CHUNKS(mode == 3 ? 3 : 1),
            .READ_AHEAD((mode % 2) != 0)
        ) dut (
            .clk, .reset, .owns_rom(1'b1), .abort(cancel), .start_valid, .start_ready, .matrix_index,
            .attention_shape('0), .attention_window(1'b0), .peak_q16,
            .descriptor_payload_byte('0), .descriptor_scales_byte('0),
            .act_valid(1'b0), .act_ready(), .activation('0), .rom_want, .rom_credit, .rom_address,
            .rom_start, .rom_valid, .rom_word('0), .scale_valid(), .scale_ready(1'b1),
            .scale_dot(), .scale_peak(), .scale_q24(), .scaled_valid(1'b0), .scaled_saturated(1'b0),
            .scaled_q16('0), .scaled_ready(), .result_valid(), .result_saturated(), .result_q16(),
            .result_row(), .result_ready(1'b1), .done_valid, .done_error, .done_ready, .idle, .fetching_scales()
        );

        task automatic start_command(logic [1:0] index, logic [31:0] peak);
            matrix_index = index;
            peak_q16 = peak;
            start_valid = 1;
            @(posedge clk);
            if (!start_ready) $fatal(1, "Mode %0d failed command admission", mode);
            @(negedge clk);
            start_valid = 0;
        endtask

        task automatic take_error;
            if (!done_valid || !done_error || rom_want != '0 || rom_credit != '0)
                $fatal(1, "Mode %0d failed idle error completion", mode);
            done_ready = 1;
            @(negedge clk);
            done_ready = 0;
            cancel = 0;
        endtask

        initial begin : exercise
            logic [1:0] reserved_bank;
            repeat (3) @(negedge clk);
            reset = 0;
            for (int index = 0; index < 4; ++index) begin
                start_command(2'(index), 32'h80000000);
                if (index <= mode) begin
                    if (done_valid || idle) $fatal(1, "Mode %0d rejected legal index %0d", mode, index);
                    cancel = 1;
                    repeat (3) @(negedge clk);
                end
                take_error();
            end
            start_command(0, 32'h80000001);
            take_error();

            // An accepted physical read must keep its credit through abort.
            start_command(0, 32'h80000000);
            repeat (3) if (rom_want == 0) @(negedge clk);
            reserved_bank = rom_want[0] ? 2'b01 : 2'b10;
            if ((rom_want & reserved_bank) == 0) $fatal(1, "Missing directed ROM request");
            rom_start = reserved_bank;
            @(negedge clk);
            rom_start = '0;
            cancel = 1;
            repeat (3) begin
                @(negedge clk);
                if (done_valid || rom_want != '0 || rom_credit != reserved_bank)
                    $fatal(1, "Mode %0d dropped or exceeded its reserved read during abort", mode);
            end
            rom_valid = reserved_bank;
            @(negedge clk);
            rom_valid = '0;
            repeat (2) @(negedge clk);
            take_error();
            tested[mode] = 1;
        end
    end

    initial begin
        wait (&tested);
        $display("PASS four matrix index modes, peak limit and both ROM abort drain implementations");
        $finish;
    end
    initial begin
        #20000ns;
        $fatal(1, "Command tests timed out");
    end
endmodule
