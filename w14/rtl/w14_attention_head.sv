// Build one head's coefficients, then run WKV against its packed state.
module w14_attention_head #(
    parameter bit EXTERNAL_NORMALIZER = 0,
    parameter bit STORE_EFFECTIVE = 0,
    parameter logic [12:0] EFFECTIVE_BASE = 13'd6831
) (
    input  logic clk, reset,
    input  logic abort,
    input  logic start_valid,
    output logic start_ready,
    input  logic first_pass, q5_state,
    input  logic [12:0] state_base, scratch_base,
    input  logic channel_valid,
    output logic channel_ready,
    output logic [3:0] channel_index,
    input  logic signed [31:0] receptance_q16, decay_input_q16, raw_key_q16,
    input  logic signed [31:0] key_norm_scale_q16, key_adjust_scale_q16, attention_gate_input_q16,
    input  logic signed [31:0] raw_value_q16, value_gate_input_q16, first_value_q16,
    output logic projection_valid,
    input  logic projection_ready,
    output logic [3:0] projection_index,
    output logic signed [31:0] projection_q16,
    output logic done_valid, done_error,
    input  logic done_ready,
    output logic [143:0] normalizer_request,
    input  logic [57:0] normalizer_response,
    output logic rom_req_valid,
    input  logic rom_req_ready,
    output logic [20:0] rom_address,
    input  logic rom_byte_valid,
    output logic rom_byte_ready,
    input  logic [7:0] rom_byte,
    input  logic rom_byte_error,
    output logic mem_req_valid,
    input  logic mem_req_ready,
    output logic [12:0] mem_req_address,
    output logic mem_req_write,
    output logic [31:0] mem_req_data,
    input  logic mem_resp_valid,
    output logic mem_resp_ready,
    input  logic mem_resp_error,
    input  logic [31:0] mem_resp_data
);
    typedef enum logic [2:0] {IDLE, BUILD, START_WKV, RUN_WKV, DONE} phase_t;
    phase_t phase;
    logic [12:0] saved_state, saved_scratch;
    logic saved_q5;
    logic operands_ready, operands_done, operands_error, operands_channel_ready;
    logic head_ready, head_done, head_error, head_saturated;
    logic build_mem_valid, build_mem_response, head_mem_valid, head_mem_response, head_mem_write;
    logic [12:0] build_mem_address, head_mem_address;
    logic [31:0] build_mem_data, head_mem_data;
    logic signed [31:0] raw_projection;
    wire building = phase == BUILD;
    wire running = phase == RUN_WKV;
    wire [13:0] scratch_end = {1'b0, scratch_base} + 14'd256;
    wire [13:0] state_end = {1'b0, state_base} + (q5_state ? 14'd48 : 14'd56);
    wire bad_map = scratch_end > 14'd7168 || state_end > 14'd7168 ||
                   ({1'b0, state_base} < scratch_end && {1'b0, scratch_base} < state_end);

    assign start_ready = !reset && phase == IDLE && operands_ready;
    assign done_valid = !reset && phase == DONE;
    assign channel_ready = building && operands_channel_ready;
    assign mem_req_valid = building ? build_mem_valid : running && head_mem_valid;
    assign mem_req_address = building ? build_mem_address : head_mem_address;
    assign mem_req_write = building || head_mem_write;
    assign mem_req_data = building ? build_mem_data : head_mem_data;
    assign mem_resp_ready = building ? build_mem_response : running && head_mem_response;
    w8_q16_transport projection_boundary (.value(raw_projection), .transported(projection_q16));

    w14_wkv_operand_stage #(
        .EXTERNAL_NORMALIZER(EXTERNAL_NORMALIZER), .STORE_EFFECTIVE(STORE_EFFECTIVE), .EFFECTIVE_BASE(EFFECTIVE_BASE)
    ) operands (
        .clk, .reset, .start_valid(start_valid && start_ready && !bad_map), .start_ready(operands_ready),
        .first_pass, .coefficient_base(scratch_base), .channel_valid(channel_valid && building),
        .channel_ready(operands_channel_ready), .channel_index, .receptance_q16, .decay_input_q16, .raw_key_q16,
        .key_norm_scale_q16, .key_adjust_scale_q16, .attention_gate_input_q16,
        .raw_value_q16, .value_gate_input_q16, .first_value_q16,
        .done_valid(operands_done), .done_error(operands_error), .done_ready(building),
        .normalizer_request, .normalizer_response, .rom_req_valid, .rom_req_ready, .rom_address,
        .rom_byte_valid, .rom_byte_ready, .rom_byte, .rom_byte_error,
        .mem_req_valid(build_mem_valid), .mem_req_ready(building && mem_req_ready), .mem_req_address(build_mem_address),
        .mem_req_data(build_mem_data), .mem_resp_valid(building && mem_resp_valid),
        .mem_resp_ready(build_mem_response), .mem_resp_error
    );

    w14_wkv_head_sram recurrence (
        .clk, .reset, .abort, .start_valid(phase == START_WKV), .start_ready(head_ready),
        .q5_state(saved_q5), .coeff_base(saved_scratch), .scratch_base(saved_scratch), .state_base(saved_state),
        .projection_valid, .projection_ready(running && projection_ready), .projection_index, .projection_q16(raw_projection),
        .done_valid(head_done), .done_error(head_error), .saturated(head_saturated), .done_ready(running),
        .mem_req_valid(head_mem_valid), .mem_req_ready(running && mem_req_ready), .mem_addr(head_mem_address),
        .mem_write(head_mem_write), .mem_write_data(head_mem_data), .mem_resp_valid(running && mem_resp_valid),
        .mem_resp_ready(head_mem_response), .mem_resp_error, .mem_read_data(mem_resp_data)
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            done_error <= 0;
        end else begin
            case (phase)
                IDLE: if (start_valid && start_ready) begin
                    saved_state <= state_base;
                    saved_scratch <= scratch_base;
                    saved_q5 <= q5_state;
                    done_error <= bad_map;
                    phase <= bad_map ? DONE : BUILD;
                end
                BUILD: if (operands_done) begin
                    done_error <= operands_error;
                    phase <= operands_error ? DONE : START_WKV;
                end
                START_WKV: if (head_ready) phase <= RUN_WKV;
                RUN_WKV: if (head_done) begin
                    done_error <= head_error || head_saturated;
                    phase <= DONE;
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
