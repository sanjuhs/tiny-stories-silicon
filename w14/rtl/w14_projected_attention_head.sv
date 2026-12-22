// Recur a W14 head from seven live SRAM projections and frozen ROM vectors.
module w14_projected_attention_head #(
    parameter bit EXTERNAL_NORMALIZER = 0,
    parameter bit STORE_EFFECTIVE = 0,
    parameter logic [12:0] EFFECTIVE_BASE = 13'd6831
) (
    input  logic clk, reset,
    input  logic abort,
    input  logic start_valid,
    output logic start_ready,
    input  logic [2:0] block_index,
    input  logic [3:0] head_index,
    input  logic [6:0][12:0] projection_bases,
    input  logic [12:0] state_base, scratch_base,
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
    typedef enum logic [1:0] {IDLE, RUN, DONE, RESET_HEAD} phase_t;
    phase_t phase;
    logic source_ready, source_done, source_error, source_drained;
    logic head_ready, head_done, head_error, head_drained;
    logic channel_valid, head_channel_ready, source_failed, head_failed;
    logic [3:0] source_channel, head_channel;
    logic signed [31:0] receptance_q16, raw_key_q16, raw_value_q16;
    logic signed [31:0] decay_input_q16, key_norm_scale_q16, key_adjust_scale_q16;
    logic signed [31:0] attention_gate_input_q16, value_gate_input_q16, first_value_q16;
    logic [1:0] memory_request, memory_ready, memory_write, memory_response, memory_response_ready;
    logic [1:0][12:0] memory_address;
    logic [1:0][31:0] memory_data;
    logic memory_error;
    logic [31:0] memory_result;
    logic [1:0] byte_request, byte_request_ready, byte_response, byte_response_ready;
    logic [1:0][20:0] byte_address;
    logic byte_error;
    logic [31:0] byte_result;
    wire running = phase == RUN;
    wire accept = start_valid && start_ready;
    wire head_reset = reset || phase == RESET_HEAD;
    wire pair_transfer = running && channel_valid && head_channel_ready && !source_failed && !head_failed;
    wire source_done_now = running && source_done;
    wire head_done_now = running && head_done;
    wire source_out_of_channels = source_drained && source_failed;

    assign start_ready = !reset && phase == IDLE && source_ready && head_ready;
    assign done_valid = !reset && phase == DONE;
    assign done_error = source_failed || head_failed;
    assign memory_write[0] = 0;
    assign memory_data[0] = '0;

    w14_attention_head_source source (
        .clk, .reset, .start_valid(accept), .start_ready(source_ready), .block_index, .head_index, .projection_bases,
        .channel_valid, .channel_ready(pair_transfer || head_failed), .channel_index(source_channel),
        .receptance_q16, .raw_key_q16, .raw_value_q16, .decay_input_q16, .key_norm_scale_q16, .key_adjust_scale_q16,
        .attention_gate_input_q16, .value_gate_input_q16, .first_value_q16,
        .done_valid(source_done), .done_error(source_error), .done_ready(running),
        .rom_req_valid(byte_request[0]), .rom_req_ready(byte_request_ready[0]), .rom_address(byte_address[0]),
        .rom_byte_valid(byte_response[0]), .rom_byte_ready(byte_response_ready[0]), .rom_byte(byte_result[7:0]),
        .rom_byte_error(byte_error),
        .mem_req_valid(memory_request[0]), .mem_req_ready(memory_ready[0]), .mem_req_address(memory_address[0]),
        .mem_resp_valid(memory_response[0]), .mem_resp_ready(memory_response_ready[0]),
        .mem_resp_error(memory_error), .mem_resp_data(memory_result)
    );

    w14_attention_head #(
        .EXTERNAL_NORMALIZER(EXTERNAL_NORMALIZER), .STORE_EFFECTIVE(STORE_EFFECTIVE), .EFFECTIVE_BASE(EFFECTIVE_BASE)
    ) head (
        .clk, .reset(head_reset), .abort, .start_valid(accept), .start_ready(head_ready),
        .first_pass(block_index == 0), .q5_state(block_index < 4), .state_base, .scratch_base,
        .channel_valid(pair_transfer), .channel_ready(head_channel_ready), .channel_index(head_channel),
        .receptance_q16, .decay_input_q16, .raw_key_q16, .key_norm_scale_q16, .key_adjust_scale_q16,
        .attention_gate_input_q16, .raw_value_q16, .value_gate_input_q16, .first_value_q16,
        .projection_valid, .projection_ready, .projection_index, .projection_q16,
        .done_valid(head_done), .done_error(head_error), .done_ready(running),
        .normalizer_request, .normalizer_response,
        .rom_req_valid(byte_request[1]), .rom_req_ready(byte_request_ready[1]), .rom_address(byte_address[1]),
        .rom_byte_valid(byte_response[1]), .rom_byte_ready(byte_response_ready[1]), .rom_byte(byte_result[7:0]),
        .rom_byte_error(byte_error),
        .mem_req_valid(memory_request[1]), .mem_req_ready(memory_ready[1]), .mem_req_address(memory_address[1]),
        .mem_req_write(memory_write[1]), .mem_req_data(memory_data[1]), .mem_resp_valid(memory_response[1]),
        .mem_resp_ready(memory_response_ready[1]), .mem_resp_error(memory_error), .mem_resp_data(memory_result)
    );

    w8_sram_arbiter #(.CLIENTS(2), .ADDR_BITS(13)) memory (
        .clk, .reset, .req_valid(memory_request), .req_ready(memory_ready), .req_address(memory_address),
        .req_write(memory_write), .req_data(memory_data), .req_enable('1),
        .resp_valid(memory_response), .resp_ready(memory_response_ready), .resp_error(memory_error), .resp_data(memory_result),
        .mem_req_valid, .mem_req_ready, .mem_req_address, .mem_req_write, .mem_req_data, .mem_req_enable(),
        .mem_resp_valid, .mem_resp_ready, .mem_resp_error, .mem_resp_data
    );

    w8_sram_arbiter #(.CLIENTS(2), .ADDR_BITS(21)) rom (
        .clk, .reset, .req_valid(byte_request), .req_ready(byte_request_ready), .req_address(byte_address),
        .req_write('0), .req_data('0), .req_enable('0), .resp_valid(byte_response), .resp_ready(byte_response_ready),
        .resp_error(byte_error), .resp_data(byte_result), .mem_req_valid(rom_req_valid), .mem_req_ready(rom_req_ready),
        .mem_req_address(rom_address), .mem_req_write(), .mem_req_data(), .mem_req_enable(),
        .mem_resp_valid(rom_byte_valid), .mem_resp_ready(rom_byte_ready),
        .mem_resp_error(rom_byte_error), .mem_resp_data({24'd0, rom_byte})
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            source_drained <= 0;
            head_drained <= 0;
            source_failed <= 0;
            head_failed <= 0;
        end else begin
            if (source_done_now) begin
                source_drained <= 1;
                source_failed <= source_error;
            end
            if (head_done_now) begin
                head_drained <= 1;
                head_failed <= head_error;
            end
            case (phase)
                IDLE: if (accept) begin
                    source_drained <= 0;
                    head_drained <= 0;
                    source_failed <= 0;
                    head_failed <= 0;
                    phase <= RUN;
                end
                RUN: if (head_drained && source_drained) phase <= DONE;
                     else if (source_out_of_channels && head_channel_ready) phase <= RESET_HEAD;
                RESET_HEAD: phase <= DONE;
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end

`ifndef SYNTHESIS
    assert property (@(posedge clk) disable iff (reset) pair_transfer |-> source_channel == head_channel)
        else $fatal(1, "W14 head input channel indices disagree");
`endif
endmodule
