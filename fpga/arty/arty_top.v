`default_nettype none
// Arty A7-100T. 100 MHz input, 1 Mbaud 8N1. One request at a time.
// RX: A5 5A | shift | 128 signed bytes | payload XOR
// TX: 5A A5 | 4096 little-endian signed scores | payload XOR
module arty_top #(
    parameter integer CLKS = 100,
    parameter [23:0] IDLE_CLKS = 24'd10000000
) (
    input wire clk, btn0, rx,
    output wire tx,
    output wire [3:0] led
);
    (* ASYNC_REG="TRUE" *) reg [2:0] reset_pipe = 3'b111;
    always @(posedge clk) reset_pipe <= {reset_pipe[1:0], btn0};
    wire reset = reset_pipe[2];
    wire [7:0] in_byte;
    wire in_valid, in_error, out_ready;
    wire [7:0] out_byte;
    wire out_valid;
    uart_rx #(.CLKS(CLKS)) receiver(clk, reset, rx, in_byte, in_valid, in_error);
    uart_tx #(.CLKS(CLKS)) sender(clk, reset, out_byte, out_valid, out_ready, tx);

    story_packet #(.IDLE_CLKS(IDLE_CLKS)) packet(
        clk, reset, in_byte, in_valid, in_error, out_byte, out_valid, out_ready, led);
endmodule
`default_nettype wire
