// Normalize a residual, mix the previous Q6 shift, and optionally commit
// the new shift. The FFN and six attention mixes share this path.
module w14_ffn_prepare #(
    parameter bit EXTERNAL_NORMALIZER = 0
) (
    input  logic clk, reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic [2:0] block_index,
    input  logic q5_state,
    input  logic attention_mix, commit_attention_shift,
    input  logic [2:0] attention_mix_index,
    input  logic [12:0] state_base, residual_base, mixed_base,
    input  logic [12:0] normalized_base,
    input  logic reuse_normalized,
    output logic done_valid, done_error,
    input  logic done_ready,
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
    output logic [31:0] mem_req_data, mem_req_enable,
    input  logic mem_resp_valid,
    output logic mem_resp_ready,
    input  logic mem_resp_error,
    input  logic [31:0] mem_resp_data,
    output logic [143:0] normalizer_request,
    input  logic [57:0] normalizer_response
);
    typedef enum logic [3:0] {IDLE, START_NORM, NORMALIZE, START_MIX, JOIN, PRODUCT, SUM, WRITE, WAIT_WRITE, DONE} phase_t;
    phase_t phase;
    logic [12:0] saved_state, saved_residual, saved_mixed, saved_normalized;
    logic saved_q5;
    logic saved_attention, saved_commit;
    logic [17:0] vector_offset;
    logic [17:0] mix_offset;
    logic norm_ready, norm_done, norm_error, norm_saturated;
    logic norm_rom_req, norm_rom_byte_ready, coeff_rom_req, coeff_rom_byte_ready;
    logic [17:0] norm_rom_addr, coeff_rom_addr;
    logic shift_ready, shift_done, shift_error, shift_saturated, shift_valid, shift_take, shift_retired;
    logic coeff_ready, coeff_done, coeff_error, coeff_valid, coeff_take, coeff_retired;
    logic [8:0] shift_index;
    logic [10:0] coeff_index;
    logic signed [31:0] shift_value, current_value, coefficient, transported_current, transported_shift;
    logic signed [31:0] saved_current, product_q16, transported_product, write_q16, transported_write;
    logic signed [63:0] product;
    logic [12:0] destination;
    logic [2:0] requests, request_ready, write_enable, responses, response_ready;
    logic [2:0][12:0] addresses;
    logic [2:0][31:0] data, bit_enable;
    logic shared_error;
    logic [31:0] shared_data;
    wire normalizing = phase == NORMALIZE;
    wire start_mix = phase == START_MIX && shift_ready && coeff_ready;
    wire mixing = phase >= JOIN && phase <= WAIT_WRITE;
    wire pair_ready = phase == JOIN && shift_valid && coeff_valid;
    wire scale_round_up = product[15:0] > 16'h8000 || (product[15:0] == 16'h8000 && product[16]);
    wire signed [48:0] scaled = $signed({product[63], product[63:16]}) + $signed({48'b0, scale_round_up});
    wire signed [32:0] sum = 33'(saved_current) + 33'(transported_product);
    wire product_range = scaled < -49'sd2147483648 || scaled > 49'sd2147483647;
    wire sum_range = sum[32] != sum[31];
    wire pair_error = coeff_index != 11'(shift_index);
    wire drained = shift_retired && coeff_retired;
    wire invalid_command = block_index >= 6 || (attention_mix && attention_mix_index >= 6);
    wire [17:0] norm_offset = saved_attention ? vector_offset : vector_offset + 18'd516;

    function automatic logic [17:0] block_vectors(input logic [2:0] block_id);
        case (block_id)
            3'd0: return 18'd0;
            3'd1: return 18'd4902;
            3'd2: return 18'd9804;
            3'd3: return 18'd14706;
            3'd4: return 18'd19608;
            default: return 18'd24510;
        endcase
    endfunction

    assign start_ready = !reset && phase == IDLE;
    assign done_valid = !reset && phase == DONE;
    assign rom_req_valid = normalizing ? norm_rom_req : mixing && coeff_rom_req;
    assign rom_byte_ready = normalizing ? norm_rom_byte_ready : mixing && coeff_rom_byte_ready;
    assign rom_address = 21'd1478778 + {3'b0, normalizing ? norm_rom_addr : coeff_rom_addr};
    wire abort_shift = mixing && (done_error || (coeff_done && coeff_error));
    assign shift_take = mixing && !abort_shift && pair_ready;
    assign coeff_take = mixing && (done_error || pair_ready);
    assign requests[2] = !reset && phase == WRITE;
    assign addresses[2] = destination;
    assign write_enable[2] = 1;
    assign data[2] = transported_write;
    assign response_ready[2] = !reset && phase == WAIT_WRITE;
    assign bit_enable[0] = '1;
    assign bit_enable[2] = '1;

    w8_layer_norm_sram #(.SRAM_BANKS(7), .EXTERNAL_NORMALIZER(EXTERNAL_NORMALIZER)) normalize (
        .clk, .reset, .start_valid(phase == START_NORM), .start_ready(norm_ready),
        .centered_affine(1'b1), .vector_length(9'd256), .epsilon_q32(32'd42950),
        .src_base(saved_residual), .dst_base(saved_normalized), .gamma_scale_base(norm_offset + 18'd256),
        .beta_scale_base(norm_offset + 18'd514), .gamma_value_base(norm_offset),
        .beta_value_base(norm_offset + 18'd258),
        .done_valid(norm_done), .done_ready(normalizing), .done_error(norm_error), .done_saturated(norm_saturated),
        .mem_req_valid(requests[0]), .mem_req_ready(request_ready[0]), .mem_addr(addresses[0]),
        .mem_write(write_enable[0]), .mem_write_data(data[0]), .mem_resp_valid(responses[0]),
        .mem_resp_ready(response_ready[0]), .mem_resp_error(shared_error), .mem_read_data(shared_data),
        .rom_req_valid(norm_rom_req), .rom_req_ready(normalizing && rom_req_ready), .rom_address(norm_rom_addr),
        .rom_byte_valid(normalizing && rom_byte_valid), .rom_byte_ready(norm_rom_byte_ready),
        .rom_byte, .rom_byte_error, .normalizer_request, .normalizer_response
    );

    w8_shift_state #(.SRAM_BANKS(7), .STATE_HEADS(16)) shift (
        .clk, .reset, .abort(abort_shift), .start_valid(start_mix), .start_ready(shift_ready),
        .pass_state_base(saved_state), .current_base(saved_normalized), .q5_matrix(saved_q5),
        .ffn_shift(!saved_attention), .read_only(!saved_commit), .result_valid(shift_valid), .result_ready(shift_take),
        .result_index(shift_index), .result_current_q16(current_value), .result_shift_q16(shift_value),
        .done_valid(shift_done), .done_ready(mixing), .done_error(shift_error), .done_saturated(shift_saturated),
        .mem_req_valid(requests[1]), .mem_req_ready(request_ready[1]), .mem_addr(addresses[1]),
        .mem_write(write_enable[1]), .mem_write_data(data[1]), .mem_bit_enable(bit_enable[1]),
        .mem_resp_valid(responses[1]), .mem_resp_ready(response_ready[1]), .mem_resp_error(shared_error),
        .mem_read_data(shared_data)
    );

    w8_packed_vector_reader blend (
        .clk, .reset, .start_valid(start_mix), .start_ready(coeff_ready),
        .scale_base(mix_offset + 18'd256), .value_base(mix_offset),
        .first_index(11'd0), .value_count(11'd256), .table_size(11'd256),
        .result_valid(coeff_valid), .result_ready(coeff_take), .result_index(coeff_index), .result_q16(coefficient),
        .done_valid(coeff_done), .done_ready(mixing), .done_error(coeff_error),
        .rom_valid(coeff_rom_req), .rom_ready(mixing && rom_req_ready), .rom_address(coeff_rom_addr),
        .rom_byte_valid(mixing && rom_byte_valid), .rom_byte_ready(coeff_rom_byte_ready), .rom_byte,
        .rom_error(rom_byte_error)
    );

    w8_q16_transport current_transport (.value(current_value), .transported(transported_current));
    w8_q16_transport shift_transport (.value(shift_value), .transported(transported_shift));
    w8_q16_transport product_transport (.value(product_q16), .transported(transported_product));
    w8_q16_transport result_transport (.value(write_q16), .transported(transported_write));

    w8_sram_arbiter #(.CLIENTS(3), .ADDR_BITS(13)) memory (
        .clk, .reset, .req_valid(requests), .req_ready(request_ready), .req_address(addresses),
        .req_write(write_enable), .req_data(data), .req_enable(bit_enable),
        .resp_valid(responses), .resp_ready(response_ready), .resp_error(shared_error), .resp_data(shared_data),
        .mem_req_valid, .mem_req_ready, .mem_req_address, .mem_req_write, .mem_req_data, .mem_req_enable,
        .mem_resp_valid, .mem_resp_ready, .mem_resp_error, .mem_resp_data
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            done_error <= 0;
            shift_retired <= 0;
            coeff_retired <= 0;
        end else begin
            if (mixing && shift_done) begin
                shift_retired <= 1;
                if (shift_error || shift_saturated) done_error <= 1;
            end
            if (mixing && coeff_done) begin
                coeff_retired <= 1;
                if (coeff_error) done_error <= 1;
            end
            case (phase)
                IDLE: if (start_valid) begin
                    vector_offset <= block_vectors(block_index);
                    mix_offset <= block_vectors(block_index) +
                        (attention_mix ? 18'd1032 + (18'(attention_mix_index) * 18'd258) : 18'd4644);
                    saved_state <= state_base;
                    saved_residual <= residual_base;
                    saved_mixed <= mixed_base;
                    saved_normalized <= normalized_base;
                    saved_q5 <= q5_state;
                    saved_attention <= attention_mix;
                    saved_commit <= !attention_mix || commit_attention_shift;
                    done_error <= invalid_command;
                    shift_retired <= 0;
                    coeff_retired <= 0;
                    phase <= invalid_command ? DONE : reuse_normalized ? START_MIX : START_NORM;
                end
                START_NORM: if (norm_ready) phase <= NORMALIZE;
                NORMALIZE: if (norm_done) begin
                    done_error <= norm_error || norm_saturated;
                    phase <= norm_error || norm_saturated ? DONE : START_MIX;
                end
                START_MIX: if (start_mix) phase <= JOIN;
                JOIN: if (drained) phase <= DONE;
                      else if (pair_ready && !done_error) begin
                          product <= transported_shift * coefficient;
                          saved_current <= transported_current;
                          destination <= saved_mixed + 13'(shift_index);
                          if (pair_error) done_error <= 1;
                          phase <= pair_error ? JOIN : PRODUCT;
                      end
                PRODUCT: begin
                    product_q16 <= scaled[31:0];
                    if (product_range) done_error <= 1;
                    phase <= product_range ? JOIN : SUM;
                end
                SUM: begin
                    write_q16 <= sum[31:0];
                    if (sum_range) done_error <= 1;
                    phase <= sum_range ? JOIN : WRITE;
                end
                WRITE: if (request_ready[2]) phase <= WAIT_WRITE;
                WAIT_WRITE: if (responses[2]) begin
                    if (shared_error) done_error <= 1;
                    phase <= JOIN;
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
