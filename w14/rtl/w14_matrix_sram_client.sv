// Drive a frozen W14 attention projection from a Q16 SRAM vector and commit
// each scaled row. A failed write aborts new matrix work and drains credits.
module w14_matrix_sram_client (
    input  logic clk, reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic [2:0] shape,
    input  logic head_window,
    input  logic [3:0] head_index,
    input  logic huffman,
    input  logic [20:0] payload, scales, lengths, offsets, size,
    input  logic [12:0] source_base, destination_base,
    input  logic source_packed,
    input  logic [31:0] source_peak_q16,
    output logic done_valid, done_error,
    input  logic done_ready,
    output logic [61:0] pack_request,
    input  logic [2:0] pack_status,
    input  logic [15:0][7:0] pack_activation,
    input  logic [31:0] pack_peak,
    output logic projection_start, projection_abort, projection_huffman,
    input  logic projection_start_ready,
    output logic [2:0] projection_shape,
    output logic projection_head_window,
    output logic [3:0] projection_head_index,
    output logic [20:0] projection_payload, projection_scales, projection_lengths, projection_offsets, projection_size,
    output logic [31:0] projection_peak,
    output logic projection_activation_valid,
    input  logic projection_activation_ready,
    output logic [15:0][7:0] projection_activation,
    input  logic projection_result_valid, projection_result_saturated,
    output logic projection_result_ready,
    input  logic [10:0] projection_result_row,
    input  logic signed [31:0] projection_result,
    input  logic projection_done, projection_error,
    output logic projection_done_ready,
    output logic mem_req_valid,
    input  logic mem_req_ready,
    output logic [12:0] mem_req_address,
    output logic mem_req_write,
    output logic [31:0] mem_req_data,
    input  logic mem_resp_valid,
    output logic mem_resp_ready,
    input  logic mem_resp_error
);
    typedef enum logic [2:0] {IDLE, START_PACK, PACK, ISSUE, RUN, DONE} phase_t;
    phase_t phase;
    logic [12:0] saved_source, saved_destination;
    logic saved_packed;
    logic [31:0] saved_peak;
    logic [8:0] output_rows, committed_rows;
    logic [3:0] beat_index;
    logic pack_ready, pack_done, pack_error;
    logic write_queued, write_pending;
    logic [12:0] write_address;
    logic [31:0] write_data;
    logic signed [31:0] transported_result;
    wire packing = phase == PACK;
    wire projecting = phase == RUN;
    wire [8:0] full_rows = shape == 2 ? 9'd32 : shape == 3 ? 9'd64 : 9'd256;
    wire [8:0] matrix_rows = head_window ? 9'd16 : full_rows;
    wire [8:0] matrix_columns = projection_shape == 4 ? 9'd32 : projection_shape == 5 ? 9'd64 : 9'd256;
    wire [3:0] final_beat = matrix_columns[7:4] - 1'b1;
    wire invalid_command = shape == 0 || shape > 5 ||
                          (head_window && ({1'b0, head_index, 4'd0} >= full_rows)) ||
                          ({1'b0, destination_base} + 14'(matrix_rows) > 14'd7168);

    assign start_ready = !reset && phase == IDLE;
    assign done_valid = !reset && phase == DONE;
    assign projection_start = !reset && phase == ISSUE;
    assign projection_abort = !reset && projecting && done_error;
    assign projection_activation_valid = !reset && projecting && !done_error;
    assign projection_result_ready = !reset && projecting && !write_queued && !write_pending;
    assign projection_done_ready = projection_result_ready;
    assign mem_req_valid = !reset && projecting && write_queued;
    assign mem_req_address = write_address;
    assign mem_req_write = 1'b1;
    assign mem_req_data = write_data;
    assign mem_resp_ready = !reset && projecting && write_pending;
    assign pack_request = {phase == START_PACK, done_valid && done_ready, saved_source,
                           matrix_columns, saved_packed, saved_peak, beat_index, packing};
    assign {pack_ready, pack_done, pack_error} = pack_status;
    assign projection_activation = pack_activation;
    assign projection_peak = pack_peak;

    w8_q16_transport transport (.value(projection_result), .transported(transported_result));

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            done_error <= 0;
            write_queued <= 0;
            write_pending <= 0;
            committed_rows <= 0;
            beat_index <= 0;
        end else begin
            case (phase)
                IDLE: if (start_valid) begin
                    saved_source <= source_base;
                    saved_destination <= destination_base;
                    saved_packed <= source_packed;
                    saved_peak <= source_peak_q16;
                    output_rows <= matrix_rows;
                    projection_huffman <= huffman;
                    projection_shape <= shape;
                    projection_head_window <= head_window;
                    projection_head_index <= head_index;
                    projection_payload <= payload;
                    projection_scales <= scales;
                    projection_lengths <= lengths;
                    projection_offsets <= offsets;
                    projection_size <= size;
                    committed_rows <= 0;
                    beat_index <= 0;
                    done_error <= invalid_command;
                    phase <= invalid_command ? DONE : START_PACK;
                end
                START_PACK: if (pack_ready) phase <= PACK;
                PACK: if (pack_done) begin
                    done_error <= pack_error;
                    phase <= pack_error ? DONE : ISSUE;
                end
                ISSUE: if (projection_start_ready) phase <= RUN;
                RUN: begin
                    if (projection_activation_valid && projection_activation_ready)
                        beat_index <= beat_index == final_beat ? 4'd0 : beat_index + 1'b1;
                    if (projection_result_valid && projection_result_ready && !done_error) begin
                        if (projection_result_saturated || projection_result_row != 11'(committed_rows) ||
                            committed_rows == output_rows) done_error <= 1;
                        else begin
                            write_address <= saved_destination + 13'(committed_rows);
                            write_data <= transported_result;
                            write_queued <= 1;
                        end
                    end
                    if (mem_req_valid && mem_req_ready) begin
                        write_queued <= 0;
                        write_pending <= 1;
                    end
                    if (mem_resp_valid && mem_resp_ready) begin
                        write_pending <= 0;
                        if (mem_resp_error) done_error <= 1;
                        else committed_rows <= committed_rows + 1'b1;
                    end
                    if (projection_done && projection_done_ready) begin
                        done_error <= done_error || projection_error || committed_rows != output_rows;
                        phase <= DONE;
                    end
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
