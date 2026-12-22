`default_nettype none
// Independent builds. Both expose the same frame format as arty_top.
module arty_spi (
    input wire clk, btn0, sclk, cs_n, mosi,
    inout wire miso,
    output wire data_ready,
    output wire [3:0] led
);
    (* ASYNC_REG="TRUE" *) reg [2:0] rst_pipe = 3'b111;
    always @(posedge clk) rst_pipe <= {rst_pipe[1:0], btn0};
    wire reset = rst_pipe[2];
    wire miso_bit, drive, valid, error, tx_valid, ready;
    wire [7:0] data, tx;
    assign miso = drive ? miso_bit : 1'bz;
    spi_link link(clk, reset, sclk, cs_n, mosi, miso_bit, drive,
                  data, valid, error, tx, tx_valid, ready, data_ready);
    story_packet packet(clk, reset, data, valid, error, tx, tx_valid, ready, led);
endmodule

module arty_i2c (
    input wire clk, btn0,
    inout wire scl, sda,
    output wire data_ready,
    output wire [3:0] led
);
    (* ASYNC_REG="TRUE" *) reg [2:0] rst_pipe = 3'b111;
    always @(posedge clk) rst_pipe <= {rst_pipe[1:0], btn0};
    wire reset = rst_pipe[2];
    wire sda_low, scl_low, valid, error, tx_valid, ready;
    wire [7:0] data, tx;
    assign sda = sda_low ? 1'b0 : 1'bz;
    assign scl = scl_low ? 1'b0 : 1'bz;
    i2c_link link(clk, reset, scl, sda, sda_low, scl_low,
                  data, valid, error, tx, tx_valid, ready, data_ready);
    story_packet packet(clk, reset, data, valid, error, tx, tx_valid, ready, led);
endmodule
`default_nettype wire
