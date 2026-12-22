`default_nettype none
// 100 MHz system clock, 100 kHz I2C. The *_low pins only enable a pull-down.
// The producer holds tx_data stable until the controller clocks its last bit.
module i2c_link (
    input  wire clk, reset, scl, sda,
    output reg  sda_low, scl_low,
    output reg  [7:0] rx_data,
    output reg  rx_valid, rx_error,
    input  wire [7:0] tx_data,
    input  wire tx_valid,
    output wire tx_ready, data_ready
);
    localparam [6:0] ADDRESS = 7'h42;
    (* ASYNC_REG = "TRUE" *) reg [1:0] scl_sync, sda_sync;
    reg prev_scl, prev_sda;
    always @(posedge clk) begin
        if (reset) begin
            {prev_scl, scl_sync} <= 3'b111;
            {prev_sda, sda_sync} <= 3'b111;
        end else begin
            {prev_scl, scl_sync} <= {scl_sync, scl};
            {prev_sda, sda_sync} <= {sda_sync, sda};
        end
    end
    wire rise = !prev_scl && scl_sync[1];
    wire fall = prev_scl && !scl_sync[1];
    wire bit_in = sda_sync[1];
    wire start_or_stop = prev_scl && scl_sync[1] && prev_sda != bit_in;

    localparam [2:0] IDLE=0, RECEIVE=1, ACK=2, RELEASE_ACK=3,
                     LOAD=4, SETUP=5, TRANSMIT=6, MASTER_ACK=7;
    reg [2:0] state, bit_index;
    reg [6:0] shift;
    reg address_phase, reading;
    reg [10:0] delay_count;

    // A controller NACK finishes the current byte. Never fetch the next byte
    // until an ACK or a new read address arrives.
    assign tx_ready = !reset && state == TRANSMIT && rise && bit_index == 7;
    assign data_ready = !reset && tx_valid;

    always @(posedge clk) begin
        rx_valid <= 0;
        rx_error <= 0;
        if (!scl_low) delay_count <= 0;
        if (reset || start_or_stop) begin
            // Repeated START and STOP after an ACK each look like one data
            // clock before the SDA transition distinguishes them.
            rx_error <= !reset && state == RECEIVE && !address_phase && bit_index > 1;
            state <= reset || bit_in ? IDLE : RECEIVE;
            address_phase <= 1;
            bit_index <= 0;
            sda_low <= 0;
            scl_low <= 0;
            delay_count <= 0;
        end else case (state)
            RECEIVE: if (rise) begin
                shift <= {shift[5:0], bit_in};
                bit_index <= bit_index + 1'b1;
                if (bit_index == 7) begin
                    if (address_phase) begin
                        reading <= bit_in;
                        // NACK reads while empty and writes while a reply waits.
                        state <= shift == ADDRESS && bit_in == tx_valid ? ACK : IDLE;
                    end else begin
                        rx_data <= {shift, bit_in};
                        state <= tx_valid ? IDLE : ACK;
                    end
                end
            end
            ACK: if (fall) begin
                sda_low <= 1;
                state <= reading ? LOAD : RELEASE_ACK;
            end
            RELEASE_ACK: if (fall) begin
                sda_low <= 0;
                rx_valid <= !address_phase;
                address_phase <= 0;
                state <= RECEIVE;
            end
            // Normally the producer has 1.5 SCL periods after tx_ready.
            // Stretch only between bytes. Bound a controller over-read even
            // when the producer has finished the entire response.
            LOAD: if (fall || scl_low) begin
                sda_low <= tx_valid && !tx_data[7];
                if (tx_valid) begin
                    delay_count <= 0;
                    state <= scl_low ? SETUP : TRANSMIT;
                end else if (&delay_count) begin
                    scl_low <= 0;
                    rx_error <= 1;
                    state <= IDLE;
                end else begin
                    scl_low <= 1;
                    delay_count <= delay_count + 1'b1;
                end
            end
            SETUP: begin
                // Give SDA at least 320 ns to settle before releasing SCL.
                delay_count <= delay_count + 1'b1;
                if (delay_count == 31) begin
                    scl_low <= 0;
                    state <= TRANSMIT;
                end
            end
            TRANSMIT: if (fall) begin
                sda_low <= !tx_data[3'd6 - bit_index];
                bit_index <= bit_index + 1'b1;
            end else if (tx_ready) begin
                bit_index <= 0;
                state <= MASTER_ACK;
            end
            MASTER_ACK: begin
                if (fall) sda_low <= 0;
                if (rise) state <= bit_in ? IDLE : LOAD;
            end
            default: state <= IDLE;
        endcase
    end
endmodule
`default_nettype wire
