// Read a W14 head's projected channels and the matching frozen bias vectors.
// The seven SRAM planes are R, K, V, W2, A2, V2, and decoded first value.
module w14_attention_head_source (
    input  logic clk, reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic [2:0] block_index,
    input  logic [3:0] head_index,
    input  logic [6:0][12:0] projection_bases,
    output logic channel_valid,
    input  logic channel_ready,
    output logic [3:0] channel_index,
    output logic signed [31:0] receptance_q16, raw_key_q16, raw_value_q16,
    output logic signed [31:0] decay_input_q16, key_norm_scale_q16, key_adjust_scale_q16,
    output logic signed [31:0] attention_gate_input_q16, value_gate_input_q16, first_value_q16,
    output logic done_valid, done_error,
    input  logic done_ready,
    output logic mem_req_valid,
    input  logic mem_req_ready,
    output logic [12:0] mem_req_address,
    input  logic mem_resp_valid,
    output logic mem_resp_ready,
    input  logic mem_resp_error,
    input  logic [31:0] mem_resp_data,
    output logic rom_req_valid,
    input  logic rom_req_ready,
    output logic [20:0] rom_address,
    input  logic rom_byte_valid,
    output logic rom_byte_ready,
    input  logic [7:0] rom_byte,
    input  logic rom_byte_error
);
    typedef enum logic [2:0] {IDLE, READ_ROW, RECEIVE_ROW, START_VECTOR, READ_VECTOR, ADAPT, SEND, DONE} phase_t;
    phase_t phase;
    logic [6:0][12:0] addresses;
    logic [3:0] saved_head;
    logic first_pass;
    logic [17:0] vector_base;
    logic [2:0] field;
    logic signed [31:0] projections [7];
    logic signed [31:0] parameters_q16 [5];
    logic signed [31:0] projected_value, parameter_q16;
    logic [17:0] parameter_offset, local_rom_address;
    logic vector_ready, vector_valid, vector_done, vector_error;
    logic adapter_ready, adapter_valid, adapter_saturated;
    logic bad_span;

    always_comb begin
        bad_span = block_index >= 6;
        for (int plane = 0; plane < 7; plane++)
            if ((block_index != 0 || plane < 5) && projection_bases[plane] > 13'd7152) bad_span = 1;
    end

    // The vectors occupy a contiguous window of 19 signed INT8 tables per block.
    assign parameter_offset = vector_base + 18'd2580 + (18'(field) * 18'd258);
    assign start_ready = !reset && phase == IDLE;
    assign done_valid = !reset && phase == DONE;
    assign mem_req_valid = !reset && phase == READ_ROW;
    assign mem_req_address = addresses[field] + 13'(channel_index);
    assign mem_resp_ready = !reset && phase == RECEIVE_ROW;
    assign rom_address = 21'd1478778 + {3'b0, local_rom_address};
    assign channel_valid = !reset && phase == SEND && adapter_valid && !adapter_saturated;
    assign receptance_q16 = projections[0];
    assign raw_key_q16 = projections[1];
    assign raw_value_q16 = projections[2];
    w8_q16_transport boundary (.value(mem_resp_data), .transported(projected_value));

    w8_packed_vector_reader vectors (
        .clk, .reset, .start_valid(phase == START_VECTOR), .start_ready(vector_ready),
        .scale_base(parameter_offset + 18'd256), .value_base(parameter_offset),
        .first_index({3'd0, saved_head, channel_index}), .value_count(11'd1), .table_size(11'd256),
        .result_valid(vector_valid), .result_ready(phase == READ_VECTOR), .result_index(), .result_q16(parameter_q16),
        .done_valid(vector_done), .done_ready(phase == READ_VECTOR), .done_error(vector_error),
        .rom_valid(rom_req_valid), .rom_ready(rom_req_ready), .rom_address(local_rom_address),
        .rom_byte_valid, .rom_byte_ready, .rom_byte, .rom_error(rom_byte_error)
    );

    w8_attention_channel_adapter adapter (
        .clk, .reset, .input_valid(phase == ADAPT), .input_ready(adapter_ready), .first_pass,
        .w2_q16(projections[3]), .a2_q16(projections[4]), .v2_q16(projections[5]),
        .w0_q16(parameters_q16[0]), .a0_q16(parameters_q16[1]), .v0_q16(parameters_q16[2]),
        .key_norm_q16(parameters_q16[3]), .key_adjust_q16(parameters_q16[4]),
        .saved_first_value_q16(projections[6]), .r_gain_q16(32'sd0), .k_gain_q16(32'sd0), .v_gain_q16(32'sd0),
        .channel_valid(adapter_valid), .channel_ready(phase == SEND && (channel_ready || adapter_saturated)),
        .decay_input_q16, .key_norm_scale_q16, .key_adjust_scale_q16, .attention_gate_input_q16,
        .value_gate_input_q16, .first_value_q16, .receptance_gain_q16(), .key_gain_q16(), .value_gain_q16(),
        .saturated(adapter_saturated)
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            channel_index <= 0;
            done_error <= 0;
        end else begin
            case (phase)
                IDLE: if (start_valid) begin
                    first_pass <= block_index == 0;
                    saved_head <= head_index;
                    addresses <= projection_bases;
                    vector_base <= 18'(block_index) * 18'd4902;
                    channel_index <= 0;
                    field <= 0;
                    projections[5] <= 0;
                    projections[6] <= 0;
                    parameters_q16[2] <= 0;
                    done_error <= bad_span;
                    phase <= bad_span ? DONE : READ_ROW;
                end
                READ_ROW: if (mem_req_ready) phase <= RECEIVE_ROW;
                RECEIVE_ROW: if (mem_resp_valid) begin
                    if (mem_resp_error) begin
                        done_error <= 1;
                        phase <= DONE;
                    end else begin
                        projections[field] <= projected_value;
                        if (field == (first_pass ? 3'd4 : 3'd6)) begin
                            field <= 0;
                            phase <= START_VECTOR;
                        end else begin
                            field <= field + 1'b1;
                            phase <= READ_ROW;
                        end
                    end
                end
                START_VECTOR: if (vector_ready) phase <= READ_VECTOR;
                READ_VECTOR: begin
                    if (vector_valid) parameters_q16[field] <= parameter_q16;
                    if (vector_done) begin
                        done_error <= vector_error;
                        if (vector_error) phase <= DONE;
                        else if (field == 4) phase <= ADAPT;
                        else begin
                            field <= first_pass && field == 1 ? 3'd3 : field + 1'b1;
                            phase <= START_VECTOR;
                        end
                    end
                end
                ADAPT: if (adapter_ready) phase <= SEND;
                SEND: if (adapter_valid && (channel_ready || adapter_saturated)) begin
                    done_error <= adapter_saturated;
                    channel_index <= channel_index + 1'b1;
                    field <= 0;
                    phase <= (&channel_index) || adapter_saturated ? DONE : READ_ROW;
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
