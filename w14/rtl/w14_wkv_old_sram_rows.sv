// Materialize a packed old head in scratch using the existing exact decoder.
// Feed rows from that tile in order. A caller may delay starting the next row.
module w14_wkv_old_sram_rows (
    input  logic clk,
    input  logic reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic q5_state,
    input  logic [12:0] scratch_base,
    input  logic [12:0] state_base,
    input  logic next_row_allowed,
    output logic row_valid,
    input  logic row_ready,
    output logic [3:0] row_index,
    output logic [15:0][31:0] row_values,
    output logic init_active,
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
    typedef enum logic [2:0] {IDLE, LOAD_START, LOAD_WAIT, BEGIN_ROW, FETCH, SEND, DONE} phase_t;
    phase_t phase;
    logic q5, pending;
    logic [12:0] scratch, state_in;
    logic [4:0] offered, received;
    logic load_ready, load_done, load_error, load_saturated, load_req, load_write, load_resp_ready;
    logic [12:0] load_addr;
    logic [31:0] load_data;

    wire fetch_active = !reset && phase == FETCH;
    wire fetch_response = fetch_active && pending && mem_resp_valid;
    wire fetch_request = fetch_active && offered < 16 && (!pending || (fetch_response && !mem_resp_error));
    wire accept_fetch = fetch_request && mem_req_ready;

    assign start_ready = !reset && phase == IDLE;
    assign row_valid = !reset && phase == SEND;
    assign done_valid = !reset && phase == DONE;
    assign init_active = !reset && (phase == LOAD_START || phase == LOAD_WAIT);
    assign mem_req_valid = (init_active && load_req) || fetch_request;
    assign mem_addr = init_active ? load_addr : scratch + {5'b0, row_index, offered[3:0]};
    assign mem_write = init_active && load_write;
    assign mem_write_data = mem_write ? load_data : '0;
    assign mem_resp_ready = init_active ? load_resp_ready : fetch_active && pending;

    w8_head_state_load #(.SRAM_BANKS(7), .SUPPORT_Q5(1)) loader (
        .clk, .reset, .start_valid(phase == LOAD_START), .start_ready(load_ready),
        .q5_state(q5), .scratch_base(scratch), .state_base(state_in),
        .done_valid(load_done), .done_ready(phase == LOAD_WAIT), .done_error(load_error),
        .done_saturated(load_saturated), .mem_req_valid(load_req), .mem_req_ready(init_active && mem_req_ready),
        .mem_addr(load_addr), .mem_write(load_write), .mem_write_data(load_data),
        .mem_resp_valid(init_active && mem_resp_valid), .mem_resp_ready(load_resp_ready),
        .mem_resp_error, .mem_read_data
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            pending <= 0;
            q5 <= 0;
            scratch <= 0;
            state_in <= 0;
            row_index <= 0;
            offered <= 0;
            received <= 0;
            done_error <= 0;
            saturated <= 0;
        end else begin
            case (phase)
                IDLE: if (start_valid) begin
                    phase <= LOAD_START;
                    q5 <= q5_state;
                    scratch <= scratch_base;
                    state_in <= state_base;
                    row_index <= 0;
                    done_error <= 0;
                    saturated <= 0;
                end
                LOAD_START: if (load_ready) phase <= LOAD_WAIT;
                LOAD_WAIT: if (load_done) begin
                    done_error <= load_error;
                    saturated <= load_saturated;
                    phase <= load_error ? DONE : BEGIN_ROW;
                end
                BEGIN_ROW: if (next_row_allowed) begin
                    offered <= 0;
                    received <= 0;
                    phase <= FETCH;
                end
                FETCH: begin
                    if (accept_fetch) begin
                        pending <= 1;
                        offered <= offered + 1'b1;
                    end else if (fetch_response) pending <= 0;
                    if (fetch_response) begin
                        if (mem_resp_error) begin
                            phase <= DONE;
                            done_error <= 1;
                        end else begin
                            row_values[received[3:0]] <= mem_read_data;
                            received <= received + 1'b1;
                            if (received == 15) phase <= SEND;
                        end
                    end
                end
                SEND: if (row_ready) begin
                    if (row_index == 15) phase <= DONE;
                    else begin
                        row_index <= row_index + 1'b1;
                        phase <= BEGIN_ROW;
                    end
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
