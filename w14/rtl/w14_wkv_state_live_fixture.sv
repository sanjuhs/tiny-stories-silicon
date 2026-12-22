// Exercise one WKV datapath and a physical-SRAM-compatible writeback service.
// The fixture supplies decoded old Q16 rows and five prepared coefficient vectors.
// done_valid with done_error invalidates this head, including any unaccepted projection.
module w14_wkv_state_live_fixture #(
    parameter bit STREAM_PACK = 1,
    parameter bit STALL_COEFFICIENTS = 0
) (
    input  logic clk,
    input  logic reset,
    input  logic config_valid,
    output logic config_ready,
    input  logic [2:0] config_vector,
    input  logic [3:0] config_column,
    input  logic signed [31:0] config_value,
    input  logic start_valid,
    output logic start_ready,
    input  logic q5_state,
    input  logic [12:0] scratch_base,
    input  logic [12:0] state_base,
    input  logic row_valid,
    output logic row_ready,
    input  logic [15:0][31:0] old_row,
    input  logic signed [31:0] row_value,
    output logic projection_valid,
    input  logic projection_ready,
    output logic signed [31:0] projection,
    output logic pack_active,
    output logic done_valid,
    input  logic done_ready,
    output logic done_error,
    output logic mem_req_valid,
    input  logic mem_req_ready,
    output logic [12:0] mem_addr,
    output logic mem_write,
    output logic [31:0] mem_write_data,
    input  logic mem_resp_valid,
    output logic mem_resp_ready,
    input  logic mem_resp_error,
    input  logic [31:0] mem_read_data
);
    logic running, rows_config_ready, rows_input_ready, rows_out_valid, capture_ready;
    logic captured, projected;
    logic [4:0] fed_rows;
    logic [15:0][31:0] updated_row;
    wire kill_rows = done_valid && done_error;
    wire config_window = start_ready && !start_valid;
    wire row_window = running && !done_valid && fed_rows < 16;
    wire output_window = running && !done_valid && rows_out_valid;
    wire capture_valid = output_window && !captured;
    wire rows_out_ready = running && !done_valid && (captured || capture_ready) &&
                          (projected || projection_ready);

    assign config_ready = config_window && rows_config_ready;
    assign row_ready = row_window && rows_input_ready;
    assign projection_valid = output_window && !projected;

    w8_wkv_v2_shared_fixture #(.PAIRED_FINISH(1), .HOLD_ESCAPE_INPUT(1), .FAST_OPERAND_BITS(23),
                              .EARLY_ROW_SCHEDULING(1), .GROUPED_FINAL_ADD(1),
                              .STALL_COEFFICIENTS(STALL_COEFFICIENTS)) rows (
        .clk, .reset(reset || kill_rows), .config_valid(config_valid && config_window),
        .config_ready(rows_config_ready), .config_vector, .config_column, .config_value,
        .row_valid(row_valid && row_window), .row_ready(rows_input_ready), .old_row, .row_value,
        .out_valid(rows_out_valid), .out_ready(rows_out_ready),
        .new_row(updated_row), .projection, .fallback_product_group()
    );

    w14_wkv_state_service #(.STREAM_PACK(STREAM_PACK)) store (
        .clk, .reset, .start_valid, .start_ready, .q5_state, .scratch_base, .state_base,
        .row_valid(capture_valid), .row_ready(capture_ready),
        .row_values(updated_row), .pack_active, .done_valid, .done_ready, .done_error,
        .mem_req_valid, .mem_req_ready, .mem_addr, .mem_write, .mem_write_data,
        .mem_resp_valid, .mem_resp_ready, .mem_resp_error, .mem_read_data
    );

    always_ff @(posedge clk) begin
        if (reset || done_valid) begin
            running <= 0;
            fed_rows <= 0;
        end else if (start_valid && start_ready) running <= 1;
        else if (row_valid && row_ready) fed_rows <= fed_rows + 1'b1;
    end

    always_ff @(posedge clk) begin
        if (reset || done_valid || (rows_out_valid && rows_out_ready)) begin
            captured <= 0;
            projected <= 0;
        end else begin
            if (capture_valid && capture_ready) captured <= 1;
            if (projection_valid && projection_ready) projected <= 1;
        end
    end
endmodule
