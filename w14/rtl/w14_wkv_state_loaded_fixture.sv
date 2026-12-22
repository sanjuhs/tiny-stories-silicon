// Run a full live head from persistent packed SRAM through WKV and back to SRAM.
// Prepared coefficients remain a fixture input. Vector 5 supplies row-local V.
// A head fault invalidates any already forwarded projections from that head.
module w14_wkv_state_loaded_fixture #(
    parameter bit EARLY_PREFETCH = 1,
    parameter bit STREAM_PACK = 1,
    parameter bit COMPACT_OLD = 0,
    parameter bit EXTERNAL_ABORT = 0
) (
    input  logic clk,
    input  logic reset,
    input  logic abort,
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
    output logic projection_valid,
    input  logic projection_ready,
    output logic signed [31:0] projection,
    output logic old_row_taken,
    output logic [15:0][31:0] old_row,
    output logic old_init_active,
    output logic pack_active,
    output logic done_valid,
    input  logic done_ready,
    output logic done_error,
    output logic saturated,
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
    typedef enum logic [1:0] {IDLE, ACTIVE, DRAIN, DONE} phase_t;
    phase_t phase;
    logic [15:0][31:0] values;
    logic [4:0] fed_rows, projected_rows;
    logic old_start_ready, old_done, old_error, old_saturated, row_valid;
    logic core_config_ready, core_start_ready, core_done, core_error, core_row_ready, core_projection_valid;
    logic [3:0] row_index;
    logic [1:0] req_valid, req_ready, req_write, resp_valid, resp_ready;
    logic [1:0][12:0] req_addr;
    logic [1:0][31:0] req_data;
    logic arb_req, arb_write, arb_resp_ready, resp_error;
    logic [12:0] arb_addr;
    logic [31:0] arb_data, resp_data;
    logic physical_pending, held_offer, held_write;
    logic [12:0] held_addr;
    logic [31:0] held_data;

    wire active = !reset && phase == ACTIVE;
    wire draining = !reset && phase == DRAIN;
    wire config_window = !reset && phase == IDLE && !start_valid;
    wire reset_clients = reset || (phase == DONE && done_error);
    wire start = start_valid && start_ready;
    wire [13:0] scratch_end = {1'b0, scratch_base} + 14'd256;
    wire [13:0] state_end = {1'b0, state_base} + (q5_state ? 14'd48 : 14'd56);
    wire invalid_span = scratch_end > 14'd7168 || state_end > 14'd7168 ||
                        ({1'b0, state_base} < scratch_end && {1'b0, scratch_base} < state_end);
    wire launch = start && !invalid_span;
    wire permit_row = EARLY_PREFETCH || fed_rows == projected_rows;
    wire retire = mem_resp_valid && mem_resp_ready;
    wire aborting = EXTERNAL_ABORT && abort;
    wire fault = aborting || (retire && mem_resp_error) || (old_done && old_error) || (core_done && core_error);
    wire accept = mem_req_valid && mem_req_ready;

    assign start_ready = !reset && phase == IDLE && old_start_ready && core_start_ready;
    assign config_ready = config_window && core_config_ready;
    assign projection_valid = active && core_projection_valid;
    assign old_row_taken = active && row_valid && core_row_ready;
    assign done_valid = !reset && phase == DONE;
    assign mem_req_valid = draining ? held_offer :
                           active && arb_req && ((!aborting && !(retire && mem_resp_error)) || held_offer);
    assign mem_addr = draining ? held_addr : arb_addr;
    assign mem_write = draining ? held_write : arb_write;
    assign mem_write_data = draining ? held_data : arb_data;
    assign mem_resp_ready = draining ? physical_pending : active && arb_resp_ready;

    if (COMPACT_OLD) begin : packed_read
        assign req_write[0] = 0;
        assign req_data[0] = 0;
        w14_wkv_old_packed_rows input_state (
            .clk, .reset(reset_clients), .start_valid(launch), .start_ready(old_start_ready),
            .q5_state, .state_base, .next_row_allowed(permit_row),
            .row_valid, .row_ready(active && core_row_ready), .row_index, .row_values(old_row),
            .init_active(old_init_active), .done_valid(old_done), .done_ready(done_valid && done_ready),
            .done_error(old_error), .saturated(old_saturated),
            .mem_req_valid(req_valid[0]), .mem_req_ready(req_ready[0]), .mem_addr(req_addr[0]),
            .mem_resp_valid(resp_valid[0]), .mem_resp_ready(resp_ready[0]), .mem_resp_error(resp_error),
            .mem_read_data(resp_data)
        );
    end else begin : scratch_read
        w14_wkv_old_sram_rows input_state (
            .clk, .reset(reset_clients), .start_valid(launch), .start_ready(old_start_ready),
            .q5_state, .scratch_base, .state_base, .next_row_allowed(permit_row),
            .row_valid, .row_ready(active && core_row_ready), .row_index, .row_values(old_row),
            .init_active(old_init_active), .done_valid(old_done), .done_ready(done_valid && done_ready),
            .done_error(old_error), .saturated(old_saturated),
            .mem_req_valid(req_valid[0]), .mem_req_ready(req_ready[0]), .mem_addr(req_addr[0]),
            .mem_write(req_write[0]), .mem_write_data(req_data[0]),
            .mem_resp_valid(resp_valid[0]), .mem_resp_ready(resp_ready[0]), .mem_resp_error(resp_error),
            .mem_read_data(resp_data)
        );
    end

    w14_wkv_state_live_fixture #(.STREAM_PACK(STREAM_PACK)) head (
        .clk, .reset(reset_clients), .config_valid(config_valid && config_window && config_vector < 5),
        .config_ready(core_config_ready), .config_vector, .config_column, .config_value,
        .start_valid(launch), .start_ready(core_start_ready), .q5_state, .scratch_base, .state_base,
        .row_valid(active && row_valid), .row_ready(core_row_ready), .old_row, .row_value(values[row_index]),
        .projection_valid(core_projection_valid), .projection_ready(active && projection_ready), .projection,
        .pack_active, .done_valid(core_done), .done_ready(done_valid && done_ready), .done_error(core_error),
        .mem_req_valid(req_valid[1]), .mem_req_ready(req_ready[1]), .mem_addr(req_addr[1]),
        .mem_write(req_write[1]), .mem_write_data(req_data[1]),
        .mem_resp_valid(resp_valid[1]), .mem_resp_ready(resp_ready[1]), .mem_resp_error(resp_error),
        .mem_read_data(resp_data)
    );

    w8_sram_arbiter #(.CLIENTS(2), .ADDR_BITS(13)) memory (
        .clk, .reset(reset_clients), .req_valid, .req_ready, .req_address(req_addr),
        .req_write, .req_data, .req_enable('1), .resp_valid, .resp_ready, .resp_error, .resp_data,
        .mem_req_valid(arb_req), .mem_req_ready(active && accept), .mem_req_address(arb_addr),
        .mem_req_write(arb_write), .mem_req_data(arb_data), .mem_req_enable(),
        .mem_resp_valid(active && mem_resp_valid), .mem_resp_ready(arb_resp_ready),
        .mem_resp_error, .mem_resp_data(mem_read_data)
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            done_error <= 0;
            saturated <= 0;
            fed_rows <= 0;
            projected_rows <= 0;
            physical_pending <= 0;
            held_offer <= 0;
        end else begin
            if (config_valid && config_ready && config_vector == 5) values[config_column] <= config_value;
            if (accept) physical_pending <= 1;
            else if (retire) physical_pending <= 0;
            if (mem_req_valid && !mem_req_ready) begin
                if (!held_offer) begin
                    held_addr <= mem_addr;
                    held_write <= mem_write;
                    held_data <= mem_write_data;
                end
                held_offer <= 1;
            end else held_offer <= 0;

            case (phase)
                IDLE: if (start) begin
                    phase <= invalid_span ? DONE : ACTIVE;
                    done_error <= invalid_span;
                    saturated <= 0;
                    fed_rows <= 0;
                    projected_rows <= 0;
                end
                ACTIVE: begin
                    if (old_row_taken) fed_rows <= fed_rows + 1'b1;
                    if (projection_valid && projection_ready) projected_rows <= projected_rows + 1'b1;
                    if (fault) begin
                        done_error <= 1;
                        saturated <= old_saturated;
                        phase <= DRAIN;
                    end else if (old_done && core_done && !physical_pending && !held_offer) begin
                        saturated <= old_saturated;
                        phase <= DONE;
                    end
                end
                DRAIN: if (!physical_pending && !held_offer) phase <= DONE;
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
