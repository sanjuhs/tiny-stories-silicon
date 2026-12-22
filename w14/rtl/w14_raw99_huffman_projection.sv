// Scan complete groups of Huffman rows from the canonical raw99 image.
// One physical ROM client switches from metadata reads to payload reads
// between groups. The caller supplies each group's signed INT8 operands.
// Begin an operand when activation_wanted is high. Error completion can leave
// earlier dots retired and cancels any remaining operands for the command.
module w14_raw99_huffman_projection #(
    parameter bit ROTATE_STRIPE = 1,
    parameter bit PAIR_WEIGHTS = 1
) (
    input  logic clk, reset, abort,
    input  logic start_valid,
    output logic start_ready,
    input  logic [10:0] rows, columns, first_row, scan_rows,
    input  logic [20:0] lengths_byte, offsets_byte, scales_byte, payload_byte, payload_bytes,
    input  logic [31:0] peak_q16,
    input  logic activation_valid,
    output logic activation_ready, activation_wanted,
    output logic [10:0] activation_index,
    input  logic signed [7:0] activation, next_activation,
    output logic dot_valid,
    input  logic dot_ready,
    output logic [10:0] dot_row,
    output logic signed [23:0] dot,
    output logic [23:0] dot_scale_q24,
    output logic [31:0] dot_peak_q16,
    output logic done_valid, done_error,
    input  logic done_ready,
    output logic [98:0] rom_want, rom_credit,
    output logic [98:0][11:0] rom_address,
    input  logic [98:0] rom_start, rom_valid,
    input  logic [98:0][31:0] rom_word
);
    typedef enum logic [2:0] {IDLE, START_META, WAIT_META, WEIGHTS, DONE} phase_t;
    phase_t phase;
    logic [10:0] row_count, column_count, base_row, last_group;
    logic [20:0] saved_lengths, saved_offsets, saved_scales, saved_payload, saved_payload_bytes;
    logic [31:0] saved_peak;
    logic [2:0] result_lane;
    logic aborted;
    logic metadata_ready, metadata_valid, metadata_error, engine_ready, engine_done, engine_error;
    logic engine_activation_ready, engine_dot_valid;
    logic [63:0] lengths;
    logic [7:0][20:0] row_begin, row_end;
    logic [7:0][23:0] row_scale_q24;
    logic [218:0] metadata_prefetch, weight_prefetch, prefetch_command;
    logic [272:0] prefetch_response;

    wire metadata_active = phase == START_META || phase == WAIT_META;
    wire weights_active = phase == WEIGHTS;
    wire cancel = abort || aborted;
    wire start_weights = phase == WAIT_META && metadata_valid && !metadata_error && !cancel;
    wire [11:0] scan_end = {1'b0, first_row} + {1'b0, scan_rows};
    wire invalid = rows == 0 || rows[2:0] != 0 || first_row[2:0] != 0 ||
                   scan_rows == 0 || scan_rows[2:0] != 0 || scan_end > {1'b0, rows} ||
                   columns == 0 || (PAIR_WEIGHTS && columns[0]) || columns > 960 || peak_q16 > 32'h80000000;

    assign start_ready = !reset && phase == IDLE;
    assign done_valid = !reset && phase == DONE;
    assign activation_wanted = !reset && weights_active && !cancel && activation_index < column_count;
    assign activation_ready = activation_wanted && engine_activation_ready;
    assign dot_valid = weights_active && !cancel && engine_dot_valid;
    assign dot_row = base_row | {8'b0, result_lane};
    assign prefetch_command = metadata_active ? metadata_prefetch : weights_active ? weight_prefetch : '0;

    w14_raw99_prefetch #(.ROTATE_STRIPE(ROTATE_STRIPE)) prefetch (
        .clk, .reset, .command(prefetch_command), .response(prefetch_response),
        .rom_want, .rom_credit, .rom_address, .rom_start, .rom_valid, .rom_word
    );

    w14_raw99_huffman_group_meta metadata (
        .clk, .reset, .abort(cancel), .start_valid(phase == START_META && !cancel), .start_ready(metadata_ready),
        .rows(row_count), .first_row(base_row), .lengths_byte(saved_lengths), .offsets_byte(saved_offsets),
        .scales_byte(saved_scales), .payload_byte(saved_payload), .payload_bytes(saved_payload_bytes),
        .done_valid(metadata_valid), .done_error(metadata_error),
        .done_ready(phase == WAIT_META && (metadata_error || cancel || engine_ready)),
        .lengths, .row_begin, .row_end, .row_scale_q24,
        .prefetch_command(metadata_prefetch), .prefetch_response(metadata_active ? prefetch_response : '0)
    );

    w14_raw99_huffman_dot #(.PAIR_WEIGHTS(PAIR_WEIGHTS)) engine (
        .clk, .reset, .abort(cancel), .start_valid(start_weights), .start_ready(engine_ready),
        .row_symbols({5'b0, column_count}), .lengths, .row_begin, .row_end, .row_scale_q24, .peak_q16(saved_peak),
        .activation_valid(activation_wanted && activation_valid), .activation_ready(engine_activation_ready),
        .activation, .next_activation, .dot_valid(engine_dot_valid), .dot_ready(weights_active && (cancel || dot_ready)),
        .dot, .dot_scale_q24, .dot_peak_q16, .done_valid(engine_done), .done_ready(weights_active),
        .done_error(engine_error),
        .prefetch_command(weight_prefetch), .prefetch_response(weights_active ? prefetch_response : '0)
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            base_row <= 0;
            result_lane <= 0;
            activation_index <= 0;
            done_error <= 0;
            aborted <= 0;
        end else begin
            if (phase != IDLE && phase != DONE && abort) aborted <= 1;
            case (phase)
                IDLE: if (start_valid) begin
                    row_count <= rows;
                    column_count <= columns;
                    saved_lengths <= lengths_byte;
                    saved_offsets <= offsets_byte;
                    saved_scales <= scales_byte;
                    saved_payload <= payload_byte;
                    saved_payload_bytes <= payload_bytes;
                    saved_peak <= peak_q16;
                    base_row <= first_row;
                    last_group <= scan_end[10:0] - 11'd8;
                    activation_index <= 0;
                    aborted <= abort;
                    done_error <= invalid || abort;
                    phase <= invalid || abort ? DONE : START_META;
                end
                START_META: if (cancel) begin
                    done_error <= 1;
                    phase <= DONE;
                end else if (metadata_ready) phase <= WAIT_META;
                WAIT_META: if (metadata_valid) begin
                    if (metadata_error || cancel) begin
                        done_error <= 1;
                        phase <= DONE;
                    end else if (engine_ready) begin
                        result_lane <= 0;
                        activation_index <= 0;
                        phase <= WEIGHTS;
                    end
                end
                WEIGHTS: begin
                    if (activation_valid && activation_ready)
                        activation_index <= activation_index + (PAIR_WEIGHTS ? 11'd2 : 11'd1);
                    if (dot_valid && dot_ready) result_lane <= result_lane + 1'b1;
                    if (engine_done) begin
                        done_error <= engine_error || cancel;
                        if (engine_error || cancel || base_row == last_group) phase <= DONE;
                        else begin
                            base_row <= base_row + 11'd8;
                            phase <= START_META;
                        end
                    end
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
