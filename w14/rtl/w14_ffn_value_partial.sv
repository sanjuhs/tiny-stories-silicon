// Accumulate three 320-column value dots per row in a reused SRAM span.
// The caller reserves 256 words until chunk 2 completes and arbitrates
// the memory port and the in-order row scaler for this client.
module w14_ffn_value_partial #(
    parameter int SRAM_WORDS = 7168
) (
    input  logic clk, reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic [1:0] chunk,
    input  logic [13:0] partial_base,
    input  logic [31:0] peak_q16,
    input  logic dot_valid, dot_error,
    output logic dot_ready,
    input  logic [10:0] dot_row,
    input  logic signed [23:0] dot,
    input  logic [23:0] dot_scale_q24,
    output logic mem_req_valid, mem_req_write,
    input  logic mem_req_ready,
    output logic [13:0] mem_addr,
    output logic [31:0] mem_write_data,
    input  logic mem_resp_valid, mem_resp_error,
    input  logic [31:0] mem_read_data,
    output logic mem_resp_ready,
    output logic scale_valid,
    input  logic scale_ready,
    output logic signed [23:0] scale_dot,
    output logic [31:0] scale_peak_q16,
    output logic [23:0] scale_weight_q24,
    input  logic scale_result_valid, scale_result_saturated,
    input  logic signed [31:0] scale_result_q16,
    output logic scale_result_ready,
    output logic result_valid,
    input  logic result_ready,
    output logic [7:0] result_row,
    output logic signed [31:0] result_q16,
    output logic done_valid, done_error, done_saturated,
    input  logic done_ready
);
    typedef enum logic [3:0] {
        IDLE, ACCEPT, READ, READ_ACK, WRITE, WRITE_ACK, SCALE, WAIT_RESULTS, DRAIN, DONE
    } phase_t;
    phase_t phase;
    logic [1:0] next_chunk;
    logic [13:0] base;
    logic [7:0] row, retired;
    logic [8:0] outstanding;
    logic signed [17:0] sum;
    logic [23:0] weight;
    logic visible_result_held;

    wire final_chunk = next_chunk == 2;
    wire scale_launch = scale_valid && scale_ready;
    wire scale_retire = scale_result_valid && scale_result_ready;
    wire invalid_start = chunk != next_chunk ||
                         {1'b0, partial_base} + 15'd256 > 15'(SRAM_WORDS) ||
                         peak_q16 > 32'h80000000 ||
                         (next_chunk != 0 && (base != partial_base || scale_peak_q16 != peak_q16));
    wire signed [31:0] prior_limit = next_chunk == 1 ? 32'sd40640 : 32'sd81280;
    wire invalid_prior = $signed(mem_read_data) > prior_limit || $signed(mem_read_data) < -prior_limit;

    if (SRAM_WORDS < 256 || SRAM_WORDS > 16384)
        initial $fatal(1, "FFN value partial span lies outside the SRAM interface");

    assign start_ready = !reset && phase == IDLE;
    assign dot_ready = !reset && phase == ACCEPT;
    assign mem_req_valid = !reset && (phase == READ || phase == WRITE);
    assign mem_req_write = phase == WRITE;
    assign mem_addr = base + 14'(row);
    assign mem_write_data = {{14{sum[17]}}, sum};
    assign mem_resp_ready = !reset && (phase == READ_ACK || phase == WRITE_ACK);
    assign scale_valid = !reset && phase == SCALE;
    assign scale_dot = {{6{sum[17]}}, sum};
    assign scale_weight_q24 = weight;
    assign result_valid = !reset && (phase != DRAIN || visible_result_held) &&
                          outstanding != 0 && scale_result_valid;
    assign scale_result_ready = !reset && outstanding != 0 &&
                               ((phase == DRAIN && !visible_result_held) || result_ready);
    assign result_row = retired;
    assign result_q16 = scale_result_q16;
    assign done_valid = !reset && phase == DONE;

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            next_chunk <= 0;
            base <= 0;
            row <= 0;
            retired <= 0;
            outstanding <= 0;
            sum <= 0;
            weight <= 0;
            scale_peak_q16 <= 0;
            done_error <= 0;
            done_saturated <= 0;
            visible_result_held <= 0;
        end else begin
            // Honor a result already offered to the consumer if another row fails.
            visible_result_held <= result_valid && !result_ready;
            if (scale_launch != scale_retire)
                outstanding <= scale_launch ? outstanding + 1'b1 : outstanding - 1'b1;
            if (scale_retire) begin
                retired <= retired + 1'b1;
                if (result_valid && scale_result_saturated) done_saturated <= 1;
            end

            case (phase)
                IDLE: if (start_valid) begin
                    row <= 0;
                    retired <= 0;
                    done_saturated <= 0;
                    done_error <= invalid_start;
                    if (invalid_start) begin
                        next_chunk <= 0;
                        phase <= DONE;
                    end else begin
                        base <= partial_base;
                        scale_peak_q16 <= peak_q16;
                        phase <= ACCEPT;
                    end
                end
                ACCEPT: if (dot_valid) begin
                    if (dot_error || dot_row != {3'd0, row} || dot < -24'sd40640 || dot > 24'sd40640) begin
                        done_error <= 1;
                        phase <= DRAIN;
                    end else begin
                        sum <= dot[17:0];
                        weight <= dot_scale_q24;
                        phase <= next_chunk == 0 ? WRITE : READ;
                    end
                end
                READ: if (mem_req_ready) phase <= READ_ACK;
                READ_ACK: if (mem_resp_valid) begin
                    if (mem_resp_error || invalid_prior) begin
                        done_error <= 1;
                        phase <= DRAIN;
                    end else begin
                        sum <= sum + $signed(mem_read_data[17:0]);
                        phase <= final_chunk ? SCALE : WRITE;
                    end
                end
                WRITE: if (mem_req_ready) phase <= WRITE_ACK;
                WRITE_ACK: if (mem_resp_valid) begin
                    if (mem_resp_error) begin
                        done_error <= 1;
                        phase <= DRAIN;
                    end else if (&row) begin
                        next_chunk <= next_chunk + 1'b1;
                        phase <= DONE;
                    end else begin
                        row <= row + 1'b1;
                        phase <= ACCEPT;
                    end
                end
                SCALE: if (scale_ready) begin
                    if (&row) phase <= WAIT_RESULTS;
                    else begin
                        row <= row + 1'b1;
                        phase <= ACCEPT;
                    end
                end
                WAIT_RESULTS: if (scale_retire && (&retired)) begin
                    next_chunk <= 0;
                    phase <= DONE;
                end
                DRAIN: if (outstanding == 0) begin
                    next_chunk <= 0;
                    phase <= DONE;
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
