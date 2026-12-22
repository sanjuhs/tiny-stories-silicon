`default_nettype none
// One byte-stream request at a time. TX data is stable until accepted.
module story_packet #(parameter [23:0] IDLE_CLKS=24'd10000000) (
    input wire clk, reset,
    input wire [7:0] in_byte,
    input wire in_valid, in_error,
    output reg [7:0] out_byte,
    output reg out_valid,
    input wire out_ready,
    output wire [3:0] led
);
    localparam [3:0] SYNC=0, SECOND=1, AMOUNT=2, VECTOR=3, CHECK=4,
                     PREFIX=5, SUFFIX=6, SCORES=7, TRAILER=8;
    reg [3:0] state;
    reg [6:0] index;
    reg [4:0] shift;
    reg [1:0] part;
    reg [7:0] checksum;
    reg error, done;
    wire sending = state >= PREFIX;
    wire [31:0] score;
    wire valid, last;
    wire load = !in_error && in_valid && state == VECTOR;
    wire start = !in_error && in_valid && state == CHECK && in_byte == checksum;
    wire accept = out_ready && out_valid;
    wire advance = accept && state == SCORES && part == 3;
    vocab_head head(clk, reset, load, start, index, in_byte, shift,
                    score, valid, last, advance);
    assign led = {error, done, sending, !reset};

    always @(*) begin
        out_valid = 1;
        case (state)
            PREFIX: out_byte = 8'h5a;
            SUFFIX: out_byte = 8'ha5;
            SCORES: begin
                out_byte = score[8*part +: 8];
                out_valid = valid;
            end
            TRAILER: out_byte = checksum;
            default: begin out_byte = 0; out_valid = 0; end
        endcase
    end

    // Abort after 100 ms of silence by default. A valid byte on the final
    // clock wins, so the parser and the head always agree on a launch.
    reg [23:0] idle;
    always @(posedge clk) begin
        if (reset || in_valid || sending || state == SYNC)
            idle <= 0;
        else
            idle <= idle + 1'b1;
        if (reset) begin
            state <= SYNC;
            done <= 0;
            error <= 0;
        end else if (sending) begin
            if (accept) case (state)
                PREFIX: state <= SUFFIX;
                SUFFIX: state <= SCORES;
                SCORES: begin
                    checksum <= checksum ^ out_byte;
                    part <= part + 1'b1;
                    if (part == 3 && last) state <= TRAILER;
                end
                TRAILER: begin state <= SYNC; done <= 1; end
                default: state <= SYNC;
            endcase
        end else if (in_error || (!in_valid && idle == IDLE_CLKS - 1'b1)) begin
            state <= SYNC;
            error <= 1;
        end else if (in_valid) case (state)
            SYNC: if (in_byte == 8'ha5) state <= SECOND;
            SECOND: if (in_byte == 8'h5a) begin
                state <= AMOUNT;
                done <= 0;
            end else if (in_byte != 8'ha5) state <= SYNC;
            AMOUNT: if (in_byte > 31) begin
                error <= 1;
                state <= SYNC;
            end else begin
                shift <= in_byte[4:0];
                checksum <= in_byte;
                index <= 0;
                state <= VECTOR;
            end
            VECTOR: begin
                checksum <= checksum ^ in_byte;
                index <= index + 1'b1;
                if (index == 127) state <= CHECK;
            end
            CHECK: begin
                error <= !start;
                checksum <= 0;
                part <= 0;
                state <= start ? PREFIX : SYNC;
            end
            default: state <= SYNC;
        endcase
    end
endmodule
`default_nettype wire
