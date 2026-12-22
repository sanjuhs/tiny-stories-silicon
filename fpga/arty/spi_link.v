`default_nettype none

// Mode 0, MSB first. One request per write selection, one byte per read
// selection. See spi.md for the oversampling and chip-select timing limits.
module spi_link (
    input  wire       clk, reset, sclk, cs_n, mosi,
    output wire       miso, miso_oe,
    output wire [7:0] rx_data,
    output wire       rx_valid, rx_error,
    input  wire [7:0] tx_data,
    input  wire       tx_valid,
    output wire       tx_ready, data_ready
);
    // SCLK is an asynchronous input, never a fabric clock.
    (* ASYNC_REG = "TRUE" *) reg [1:0] cs_pipe, sclk_pipe, mosi_pipe;
    always @(posedge clk) begin
        cs_pipe   <= reset ? 2'b11 : {cs_pipe[0], cs_n};
        sclk_pipe <= reset ? 2'b00 : {sclk_pipe[0], sclk};
        mosi_pipe <= reset ? 2'b00 : {mosi_pipe[0], mosi};
    end

    reg active, reading, prior_sclk;
    reg [3:0] bits;
    reg [7:0] shifter;
    wire selected = !cs_pipe[1];
    wire rising = !prior_sclk && sclk_pipe[1];
    wire falling = prior_sclk && !sclk_pipe[1];
    wire finish = !reset && active && !selected;

    assign rx_data = {shifter[6:0], mosi_pipe[1]};
    assign rx_valid = !reset && selected && active && !reading && rising && bits == 7;
    assign rx_error = finish && (reading ? bits != 8 : bits != 0);
    // A short or overlong read leaves the same byte pending for retry.
    assign tx_ready = finish && reading && bits == 8;
    assign data_ready = !reset && !selected && !active && tx_valid;
    assign miso = shifter[7];
    // Release the shared wire immediately when the master raises CS.
    assign miso_oe = !reset && !cs_n && reading;

    always @(posedge clk) begin
        if (reset) begin
            active <= 0;
            reading <= 0;
            prior_sclk <= 0;
            bits <= 0;
            shifter <= 0;
        end else begin
            active <= selected;
            prior_sclk <= sclk_pipe[1];
            if (!selected) begin
                reading <= 0;
            end else if (!active) begin
                // The response may start while the request is still selected.
                // Latch direction only at the start of a new selection.
                reading <= tx_valid;
                shifter <= tx_data;
                bits <= 0;
            end else if (reading) begin
                if (rising && bits < 9) bits <= bits + 1'b1;
                if (falling) shifter <= {shifter[6:0], 1'b0};
            end else if (rising) begin
                shifter <= rx_data;
                bits <= bits == 7 ? 0 : bits + 1'b1;
            end
        end
    end
endmodule

`default_nettype wire
