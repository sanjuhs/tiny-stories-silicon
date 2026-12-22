module w8_norm_isqrt (
    input logic clk,
    input logic reset,
    input logic req_valid,
    output logic req_ready,
    input logic [63:0] radicand,
    output logic resp_valid,
    input logic resp_ready,
    output logic [31:0] root,
    output logic [32:0] remainder
);
    logic [5:0] pairs_left;
    logic [63:0] source;
    logic [31:0] partial_root;
    logic [33:0] partial_remainder;
    logic [33:0] next_trial, shifted_remainder, next_remainder;
    logic [31:0] next_root;
    logic keep_bit, done;

    assign req_ready = !reset && pairs_left == 0 && (!done || resp_ready);
    assign resp_valid = !reset && done;

    // After bringing in the next two bits, subtract (2r+1)^2 - (2r)^2
    // exactly when the next root digit can be one.
    assign shifted_remainder = (partial_remainder << 2) | {32'b0, source[63:62]};
    assign next_trial = {partial_root, 2'b01};
    assign keep_bit = shifted_remainder >= next_trial;
    assign next_remainder = keep_bit ? shifted_remainder - next_trial : shifted_remainder;
    assign next_root = {partial_root[30:0], keep_bit};

    always_ff @(posedge clk) begin
        if (reset) begin
            pairs_left <= 0;
            source <= 0;
            partial_root <= 0;
            partial_remainder <= 0;
            root <= 0;
            remainder <= 0;
            done <= 1'b0;
        end else begin
            if (resp_valid && resp_ready)
                done <= 1'b0;

            if (req_valid && req_ready) begin
                pairs_left <= 32;
                source <= radicand;
                partial_root <= 0;
                partial_remainder <= 0;
            end else if (pairs_left != 0) begin
                pairs_left <= pairs_left - 1'b1;
                source <= source << 2;
                partial_root <= next_root;
                partial_remainder <= next_remainder;
                if (pairs_left == 1) begin
                    root <= next_root;
                    remainder <= next_remainder[32:0];
                    done <= 1'b1;
                end
            end
        end
    end
endmodule
