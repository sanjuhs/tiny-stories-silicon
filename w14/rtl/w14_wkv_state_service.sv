// Capture live WKV output through the existing scalar SRAM tile.
// Sequential request responses may retire while the next word is accepted.
module w14_wkv_state_service #(
    parameter int SRAM_BANKS = 7,
    parameter bit STREAM_PACK = 1,
    localparam int ADDR_BITS = 10 + $clog2(SRAM_BANKS)
) (
    input  logic clk,
    input  logic reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic q5_state,
    input  logic [ADDR_BITS-1:0] scratch_base,
    input  logic [ADDR_BITS-1:0] state_base,
    input  logic row_valid,
    output logic row_ready,
    input  logic [15:0][31:0] row_values,
    output logic pack_active,
    output logic done_valid,
    input  logic done_ready,
    output logic done_error,
    output logic mem_req_valid,
    input  logic mem_req_ready,
    output logic [ADDR_BITS-1:0] mem_addr,
    output logic mem_write,
    output logic [31:0] mem_write_data,
    input  logic mem_resp_valid,
    output logic mem_resp_ready,
    input  logic mem_resp_error,
    input  logic [31:0] mem_read_data
);
    typedef enum logic [2:0] {IDLE, CAPTURE, PACK_START, PACK_WAIT, DONE} phase_t;
    phase_t phase;
    logic q5, scratch_pending, row_held;
    logic [ADDR_BITS-1:0] scratch, state_out;
    logic [8:0] captured_words;
    logic [15:0][31:0] staged_row, column_peaks;
    logic [31:0] capture_word;
    logic peak_pending;
    logic pack_ready, pack_done, pack_error, pack_req, pack_write, pack_resp_ready;
    logic [ADDR_BITS-1:0] pack_addr;
    logic [31:0] pack_data;

    wire [ADDR_BITS:0] scratch_end = {1'b0, scratch_base} + (ADDR_BITS+1)'(256);
    wire [ADDR_BITS:0] state_end = {1'b0, state_base} + (ADDR_BITS+1)'(q5_state ? 48 : 56);
    wire [ADDR_BITS:0] capacity = (ADDR_BITS+1)'(SRAM_BANKS * 1024);
    wire invalid_span = scratch_end > capacity || state_end > capacity ||
                        ({1'b0, state_base} < scratch_end && {1'b0, scratch_base} < state_end);
    wire in_capture = !reset && phase == CAPTURE;
    wire ack_capture = in_capture && scratch_pending && mem_resp_valid;
    wire issue_capture = in_capture && row_held && (!scratch_pending || (ack_capture && !mem_resp_error));
    wire accept_capture = issue_capture && mem_req_ready;
    wire [3:0] column = captured_words[3:0];
    wire [3:0] next_column = column + 1'b1;

    if (SRAM_BANKS < 1) initial $fatal(1, "At least one SRAM bank is required");

    assign start_ready = !reset && phase == IDLE;
    assign row_ready = in_capture && !row_held && captured_words < 256 && !(ack_capture && mem_resp_error);
    assign pack_active = !reset && (phase == PACK_START || phase == PACK_WAIT);
    assign done_valid = !reset && phase == DONE;
    assign mem_req_valid = issue_capture || (pack_active && pack_req);
    assign mem_addr = pack_active ? pack_addr : scratch + ADDR_BITS'(captured_words);
    assign mem_write = pack_active ? pack_write : in_capture;
    assign mem_write_data = pack_active ? pack_data : capture_word;
    assign mem_resp_ready = (in_capture && scratch_pending) || (pack_active && pack_resp_ready);

    if (STREAM_PACK) begin : streaming_pack
        logic [3:0] peak_column;
        logic [31:0] magnitude;
        wire improve = peak_pending && magnitude > column_peaks[peak_column];

        // Successive samples of a column are sixteen accepted writes apart.
        // Register the magnitude and decode one enable per stored column.
        always_ff @(posedge clk) begin
            if (reset) peak_pending <= 0;
            else begin
                peak_pending <= accept_capture;
                if (accept_capture) begin
                    peak_column <= column;
                    magnitude <= capture_word[31] ? ~capture_word + 1'b1 : capture_word;
                end
            end
        end
        for (genvar col = 0; col < 16; col++) begin : peak_register
            always_ff @(posedge clk) begin
                if (start_valid && start_ready) column_peaks[col] <= 0;
                else if (improve && peak_column == 4'(col)) column_peaks[col] <= magnitude;
            end
        end

        w14_wkv_pack_pipeline #(.ADDR_BITS(ADDR_BITS)) pack_core (
            .clk, .reset, .start_valid(phase == PACK_START), .start_ready(pack_ready),
            .q5_state(q5), .scratch_base(scratch), .state_base(state_out), .column_peaks,
            .done_valid(pack_done), .done_ready(phase == PACK_WAIT), .done_error(pack_error),
            .mem_req_valid(pack_req), .mem_req_ready(pack_active && mem_req_ready),
            .mem_addr(pack_addr), .mem_write(pack_write), .mem_write_data(pack_data),
            .mem_resp_valid(pack_active && mem_resp_valid), .mem_resp_ready(pack_resp_ready),
            .mem_resp_error, .mem_read_data
        );
    end else begin : baseline_pack
        assign peak_pending = 0;
        assign column_peaks = '0;
        w8_head_state_writeback #(.SRAM_BANKS(SRAM_BANKS), .SUPPORT_Q5(1),
                                  .PIPELINED_CODES(1), .OVERLAP_TILE_READS(1)) pack_core (
            .clk, .reset, .start_valid(phase == PACK_START), .start_ready(pack_ready),
            .q5_state(q5), .scratch_base(scratch), .state_base(state_out),
            .done_valid(pack_done), .done_ready(phase == PACK_WAIT), .done_error(pack_error),
            .mem_req_valid(pack_req), .mem_req_ready(pack_active && mem_req_ready),
            .mem_addr(pack_addr), .mem_write(pack_write), .mem_write_data(pack_data),
            .mem_resp_valid(pack_active && mem_resp_valid), .mem_resp_ready(pack_resp_ready),
            .mem_resp_error, .mem_read_data
        );
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            done_error <= 0;
            q5 <= 0;
            scratch <= 0;
            state_out <= 0;
            captured_words <= 0;
            scratch_pending <= 0;
            row_held <= 0;
        end else begin
            case (phase)
                IDLE: if (start_valid) begin
                    phase <= invalid_span ? DONE : CAPTURE;
                    done_error <= invalid_span;
                    q5 <= q5_state;
                    scratch <= scratch_base;
                    state_out <= state_base;
                    captured_words <= 0;
                    scratch_pending <= 0;
                    row_held <= 0;
                end
                CAPTURE: begin
                    if (row_valid && row_ready) begin
                        row_held <= 1;
                        staged_row <= row_values;
                        capture_word <= row_values[0];
                    end
                    if (accept_capture) begin
                        scratch_pending <= 1;
                        captured_words <= captured_words + 1'b1;
                        if (column == 15) row_held <= 0;
                        else capture_word <= staged_row[next_column];
                    end else if (ack_capture) scratch_pending <= 0;
                    if (ack_capture && mem_resp_error) begin
                        done_error <= 1;
                        phase <= DONE;
                    end else if (captured_words == 256 && !scratch_pending && !peak_pending) phase <= PACK_START;
                end
                PACK_START: if (pack_ready) phase <= PACK_WAIT;
                PACK_WAIT: if (pack_done) begin
                    done_error <= pack_error;
                    phase <= DONE;
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
