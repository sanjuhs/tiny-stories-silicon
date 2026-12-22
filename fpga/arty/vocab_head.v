`default_nettype none
// One output row at a time. The host supplies 128 signed INT8 activations
// before each launch. Backpressure can hold a result for any number of clocks.
module vocab_head (
    input  wire clk, reset, load, start,
    input  wire [6:0] index,
    input  wire [7:0] activation,
    input  wire [4:0] shift,
    output reg  signed [31:0] score,
    output wire valid, last,
    input  wire ready
);
    (* rom_style = "block" *) reg [31:0] weights [0:65535];
    (* rom_style = "block" *) reg [15:0] scales [0:4095];
    initial begin
        $readmemh("weights.hex", weights);
        $readmemh("scales.hex", scales);
    end

    reg [11:0] row;
    reg [6:0] col;
    reg [31:0] word;
    reg signed [15:0] scale;
    reg signed [7:0] features [0:127];
    reg signed [7:0] x;
    always @(posedge clk) begin
        if (load) features[index] <= activation;
        word  <= weights[{row, col[6:3]}];
        scale <= scales[row];
        x     <= features[col];
    end

    // The largest possible dot is 128 * (-128) * (-8) = +131072.
    // Use 19 signed bits for the dot and 35 for its product with the scale.
    reg signed [3:0] weight;
    reg signed [11:0] product;
    reg signed [18:0] sum;
    reg signed [34:0] scaled;
    reg [4:0] amount;
    reg signed [34:0] bias;
    localparam [3:0] IDLE=0, READ=1, SELECT=2, MUL=3, ADD=4,
                     SCALE=5, ROUND=6, SHIFT=7, HOLD=8;
    reg [3:0] state;
    assign valid = state == HOLD;
    assign last = row == 4095;
    wire signed [34:0] shifted = scaled >>> amount;
    always @(posedge clk) begin
        if (reset)
            state <= IDLE;
        else case (state)
            IDLE: if (start) begin
                row <= 0;
                col <= 0;
                sum <= 0;
                amount <= shift;
                bias <= shift == 0 ? 0 : 35'sd1 <<< (shift - 1'b1);
                state <= READ;
            end
            READ: state <= SELECT; // Synchronous block RAM latency
            SELECT: begin
                weight <= word[4*col[2:0] +: 4];
                state <= MUL;
            end
            MUL: begin
                product <= x * weight;
                state <= ADD;
            end
            ADD: begin
                sum <= sum + {{7{product[11]}},product};
                col <= col + 1'b1;
                state <= col == 127 ? SCALE : READ;
            end
            SCALE: begin
                scaled <= sum * scale;
                state <= ROUND;
            end
            ROUND: begin
                scaled <= scaled + bias;
                state <= SHIFT;
            end
            SHIFT: begin
                score <= shifted[31:0];
                state <= HOLD;
            end
            HOLD: if (ready) begin
                row <= row + 1'b1;
                sum <= 0;
                state <= last ? IDLE : READ;
            end
            default: state <= IDLE;
        endcase
    end
endmodule
`default_nettype wire
