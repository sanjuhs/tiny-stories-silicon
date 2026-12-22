// Load one prepared W14 head's six Q16 coefficient planes from SRAM, run
// the recurrent head, and commit its packed state through the same port.
module w14_wkv_head_sram (
    input  logic clk, reset,
    input  logic abort,
    input  logic start_valid,
    output logic start_ready,
    input  logic q5_state,
    input  logic [12:0] coeff_base, scratch_base, state_base,
    output logic projection_valid,
    input  logic projection_ready,
    output logic [3:0] projection_index,
    output logic signed [31:0] projection_q16,
    output logic done_valid, done_error, saturated,
    input  logic done_ready,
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
    typedef enum logic [2:0] {IDLE, REQUEST, RECEIVE, START_HEAD, RUN_HEAD, DONE} phase_t;
    phase_t phase;
    logic q5;
    logic [12:0] saved_coeff, saved_scratch, saved_state;
    logic [6:0] coeff_index;
    logic coeff_ready, head_ready, head_done, head_error, head_saturated;
    logic head_projection_valid, head_mem_valid, head_mem_ready, head_mem_write, head_mem_response_ready;
    logic [12:0] head_mem_addr;
    logic [31:0] head_mem_data;

    wire running = phase == RUN_HEAD;
    wire invalid_span = {1'b0, coeff_base} + 14'd96 > 14'd7168 ||
                        {1'b0, scratch_base} + 14'd256 > 14'd7168 ||
                        {1'b0, state_base} + (q5_state ? 14'd48 : 14'd56) > 14'd7168;
    wire take_coeff = phase == RECEIVE && mem_resp_valid && mem_resp_ready;

    assign start_ready = !reset && phase == IDLE;
    assign done_valid = !reset && phase == DONE;
    assign projection_valid = !reset && running && head_projection_valid;
    assign mem_req_valid = !reset && (phase == REQUEST || (running && head_mem_valid));
    assign mem_addr = running ? head_mem_addr : saved_coeff + 13'(coeff_index);
    assign mem_write = running && head_mem_write;
    assign mem_write_data = running ? head_mem_data : '0;
    assign mem_resp_ready = !reset && (phase == RECEIVE ? mem_resp_error || coeff_ready :
                                       running && head_mem_response_ready);
    assign head_mem_ready = running && mem_req_ready;

    w14_wkv_state_loaded_fixture #(.COMPACT_OLD(1'b1), .EXTERNAL_ABORT(1'b1)) head (
        .clk, .reset, .abort(running && abort), .config_valid(phase == RECEIVE && !reset && mem_resp_valid && !mem_resp_error),
        .config_ready(coeff_ready), .config_vector(coeff_index[6:4]), .config_column(coeff_index[3:0]),
        .config_value(mem_read_data), .start_valid(phase == START_HEAD), .start_ready(head_ready),
        .q5_state(q5), .scratch_base(saved_scratch), .state_base(saved_state),
        .projection_valid(head_projection_valid), .projection_ready(running && projection_ready),
        .projection(projection_q16), .old_row_taken(), .old_row(), .old_init_active(), .pack_active(),
        .done_valid(head_done), .done_ready(running), .done_error(head_error), .saturated(head_saturated),
        .mem_req_valid(head_mem_valid), .mem_req_ready(head_mem_ready), .mem_addr(head_mem_addr),
        .mem_write(head_mem_write), .mem_write_data(head_mem_data), .mem_resp_valid(running && mem_resp_valid),
        .mem_resp_ready(head_mem_response_ready), .mem_resp_error, .mem_read_data
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            coeff_index <= 0;
            projection_index <= 0;
            done_error <= 0;
            saturated <= 0;
        end else begin
            case (phase)
                IDLE: if (start_valid) begin
                    q5 <= q5_state;
                    saved_coeff <= coeff_base;
                    saved_scratch <= scratch_base;
                    saved_state <= state_base;
                    coeff_index <= 0;
                    projection_index <= 0;
                    saturated <= 0;
                    done_error <= invalid_span;
                    phase <= invalid_span ? DONE : REQUEST;
                end
                REQUEST: if (mem_req_ready) phase <= RECEIVE;
                RECEIVE: if (take_coeff) begin
                    if (mem_resp_error) begin
                        done_error <= 1;
                        phase <= DONE;
                    end else if (coeff_index == 7'd95) phase <= START_HEAD;
                    else begin
                        coeff_index <= coeff_index + 1'b1;
                        phase <= REQUEST;
                    end
                end
                START_HEAD: if (head_ready) phase <= RUN_HEAD;
                RUN_HEAD: begin
                    if (projection_valid && projection_ready) projection_index <= projection_index + 1'b1;
                    if (head_done) begin
                        done_error <= head_error;
                        saturated <= head_saturated;
                        phase <= DONE;
                    end
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
