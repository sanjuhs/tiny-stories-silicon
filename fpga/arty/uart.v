`default_nettype none

// 8N1, least significant bit first. CLKS is the clock cycles per bit
// (at least four). The default gives 1 Mbaud from the Arty's 100 MHz clock.
module uart_rx #(parameter integer CLKS = 100) (
    input  wire       clk, reset, rx,
    output reg  [7:0] data,
    output reg        valid, error
);
    localparam integer WIDTH = $clog2(CLKS);
    localparam integer RELOAD = CLKS - 1;
    localparam [2:0] IDLE = 0, START = 1, BITS = 2, STOP = 3, WAIT_HIGH = 4;

    (* ASYNC_REG = "TRUE" *) reg rx_meta, rx_sync;
    always @(posedge clk) begin
        rx_meta <= reset ? 1'b1 : rx;
        rx_sync <= reset ? 1'b1 : rx_meta;
    end

    reg [2:0] state, bit_index;
    reg [WIDTH-1:0] ticks;
    reg [7:0] buffer;
    always @(posedge clk) begin
        valid <= 0;
        error <= 0;
        if (reset) begin
            state <= IDLE;
            ticks <= 0;
            bit_index <= 0;
            buffer <= 0;
            data <= 0;
        end else if (ticks != 0) begin
            ticks <= ticks - 1'b1;
        end else begin
            case (state)
                IDLE: if (!rx_sync) begin
                    // Confirm low at the start bit's center to reject glitches.
                    ticks <= RELOAD[WIDTH-1:0] >> 1;
                    state <= START;
                end
                START: if (rx_sync) begin
                    state <= IDLE;
                end else begin
                    ticks <= RELOAD[WIDTH-1:0];
                    bit_index <= 0;
                    state <= BITS;
                end
                BITS: begin
                    buffer[bit_index] <= rx_sync;
                    ticks <= RELOAD[WIDTH-1:0];
                    if (bit_index == 7)
                        state <= STOP;
                    else
                        bit_index <= bit_index + 1'b1;
                end
                STOP: if (rx_sync) begin
                    data <= buffer;
                    valid <= 1;
                    state <= IDLE;
                end else begin
                    // One error per break. Require idle before resynchronizing.
                    error <= 1;
                    state <= WAIT_HIGH;
                end
                WAIT_HIGH: if (rx_sync) state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end
endmodule

module uart_tx #(parameter integer CLKS = 100) (
    input  wire       clk, reset,
    input  wire [7:0] data,
    input  wire       valid,
    output wire       ready,
    output reg        tx
);
    localparam integer WIDTH = $clog2(CLKS);
    localparam integer RELOAD = CLKS - 1;
    reg [WIDTH-1:0] ticks;
    reg [3:0] bits_left;
    reg [8:0] frame;

    // Accept the next byte at the end of the stop bit with no idle gap.
    assign ready = !reset && (bits_left == 0 || (bits_left == 1 && ticks == 0));
    always @(posedge clk) begin
        if (reset) begin
            tx <= 1;
            ticks <= 0;
            bits_left <= 0;
            frame <= 0;
        end else if (ready) begin
            if (valid) begin
                tx <= 0;
                frame <= {1'b1, data};
                ticks <= RELOAD[WIDTH-1:0];
                bits_left <= 10;
            end else begin
                bits_left <= 0;
                tx <= 1;
            end
        end else if (ticks != 0) begin
            ticks <= ticks - 1'b1;
        end else begin
            tx <= frame[0];
            frame <= {1'b1, frame[8:1]};
            ticks <= RELOAD[WIDTH-1:0];
            bits_left <= bits_left - 1'b1;
        end
    end
endmodule

`default_nettype wire
