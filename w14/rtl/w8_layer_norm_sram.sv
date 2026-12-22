// Connect the rescannable normalizer to scratch SRAM and packed INT8 affine vectors.
module w8_layer_norm_sram #(
    parameter int SRAM_BANKS = 16,
    parameter bit EXTERNAL_NORMALIZER = 0,
    localparam int ADDR_BITS = 10 + $clog2(SRAM_BANKS)
) (
    input  logic clk,
    input  logic reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic centered_affine,
    input  logic [8:0] vector_length,
    input  logic [31:0] epsilon_q32,
    input  logic [ADDR_BITS-1:0] src_base,
    input  logic [ADDR_BITS-1:0] dst_base,
    input  logic [17:0] gamma_scale_base,
    input  logic [17:0] beta_scale_base,
    input  logic [17:0] gamma_value_base,
    input  logic [17:0] beta_value_base,
    output logic done_valid,
    input  logic done_ready,
    output logic done_error,
    output logic done_saturated,
    output logic mem_req_valid,
    input  logic mem_req_ready,
    output logic [ADDR_BITS-1:0] mem_addr,
    output logic mem_write,
    output logic [31:0] mem_write_data,
    input  logic mem_resp_valid,
    output logic mem_resp_ready,
    input  logic mem_resp_error,
    input  logic [31:0] mem_read_data,
    output logic rom_req_valid,
    input  logic rom_req_ready,
    output logic [17:0] rom_address,
    input  logic rom_byte_valid,
    output logic rom_byte_ready,
    input  logic [7:0] rom_byte,
    input  logic rom_byte_error,
    output logic [143:0] normalizer_request,
    input  logic [57:0] normalizer_response
);
    typedef enum logic [3:0] {
        IDLE, READ_SCALE, WAIT_SCALE, CHECK_SCALE, LAUNCH, RUN, WAIT_VALUE, READ_GAMMA, WAIT_GAMMA,
        READ_BETA, WAIT_BETA, PROVIDE, WAIT_STORE, DONE
    } phase_t;
    phase_t phase;
    logic [ADDR_BITS-1:0] source, destination;
    logic [17:0] gamma_scale_addr, beta_scale_addr, gamma_addr, beta_addr;
    logic active_affine, read_coefficients;
    logic [8:0] length, affine_index, result_index, read_index;
    logic [31:0] epsilon, scale_bits;
    logic [1:0] scale_byte_index;
    logic [23:0] gamma_scale, beta_scale;
    logic gamma_error, beta_error;
    logic norm_start_ready, norm_read_valid, norm_read_ready, norm_read_affine;
    logic norm_value_ready, norm_out_valid, norm_out_ready, norm_done, norm_error, norm_saturated;
    logic signed [31:0] value_q16, gamma_q16, beta_q16, result_q16;
    wire [ADDR_BITS:0] src_end = {1'b0, src_base} + (ADDR_BITS+1)'(vector_length);
    wire [ADDR_BITS:0] dst_end = {1'b0, dst_base} + (ADDR_BITS+1)'(vector_length);
    wire overlaps = src_base != dst_base && {1'b0, src_base} < dst_end && {1'b0, dst_base} < src_end;
    wire bad_map = vector_length == 0 || vector_length > 384 || overlaps ||
                   src_end > (ADDR_BITS+1)'(SRAM_BANKS * 1024) || dst_end > (ADDR_BITS+1)'(SRAM_BANKS * 1024) ||
                   (centered_affine && (gamma_scale_base == 262143 || beta_scale_base == 262143 ||
                    {1'b0, gamma_value_base} + 19'(vector_length) > 262144 ||
                    {1'b0, beta_value_base} + 19'(vector_length) > 262144));
    wire bad_transfer = (mem_resp_valid && mem_resp_ready && mem_resp_error) ||
                        (rom_byte_valid && rom_byte_ready && rom_byte_error);
    wire taking_read = phase == RUN && norm_read_valid;
    wire taking_write = phase == RUN && norm_out_valid;

    function automatic logic signed [31:0] scale_code(input logic signed [7:0] code, input logic [23:0] scale);
        logic signed [32:0] product;
        logic signed [31:0] base;
        begin
            product = code * $signed({1'b0, scale});
            base = $signed({{7{product[32]}}, product[32:8]});
            scale_code = base + $signed({31'b0, product[7:0] > 128 || (product[7:0] == 128 && product[8])});
        end
    endfunction

    assign start_ready = !reset && phase == IDLE;
    assign done_valid = !reset && phase == DONE;
    assign mem_req_valid = !reset && (taking_read || taking_write);
    assign mem_write = taking_write;
    assign mem_addr = taking_write ? destination + ADDR_BITS'(result_index) : source + ADDR_BITS'(read_index);
    assign mem_write_data = result_q16;
    assign mem_resp_ready = !reset && (phase == WAIT_VALUE || phase == WAIT_STORE);
    assign norm_read_ready = !reset && taking_read && mem_req_ready;
    assign norm_out_ready = !reset && phase == WAIT_STORE && mem_resp_valid && !mem_resp_error;
    assign rom_req_valid = !reset && (phase == READ_SCALE || phase == READ_GAMMA || phase == READ_BETA);
    assign rom_byte_ready = !reset && (phase == WAIT_SCALE || phase == WAIT_GAMMA || phase == WAIT_BETA);

    always_comb begin
        case (phase)
            READ_SCALE, WAIT_SCALE: rom_address =
                (scale_byte_index[1] ? beta_scale_addr : gamma_scale_addr) + 18'(scale_byte_index[0]);
            READ_GAMMA, WAIT_GAMMA: rom_address = gamma_addr + 18'(affine_index);
            default: rom_address = beta_addr + 18'(affine_index);
        endcase
    end

    w8_weight_scale_q24 inverse_gamma (
        .fp32(1'b0), .ieee_bits({16'b0, scale_bits[15:0]}), .scale_q24(gamma_scale), .range_error(gamma_error)
    );
    w8_weight_scale_q24 inverse_beta (
        .fp32(1'b0), .ieee_bits({16'b0, scale_bits[31:16]}), .scale_q24(beta_scale), .range_error(beta_error)
    );

    wire cancel_normalizer = reset || (phase == DONE && done_error);
    if (EXTERNAL_NORMALIZER) begin : shared_normalizer
        assign normalizer_request = {cancel_normalizer, (phase == LAUNCH), active_affine, length, epsilon,
            norm_read_ready, (phase == PROVIDE), value_q16, gamma_q16, beta_q16, norm_out_ready, (phase == RUN)};
        assign {norm_start_ready, norm_read_valid, read_index, norm_read_affine, norm_value_ready,
            norm_out_valid, result_index, result_q16, norm_done, norm_error, norm_saturated} = normalizer_response;
    end else begin : local_normalizer
        assign normalizer_request = '0;
        w8_vector_norm norm (
            .clk, .reset(cancel_normalizer), .start_valid(phase == LAUNCH),
            .start_ready(norm_start_ready), .centered_affine(active_affine), .vector_length(length), .epsilon_q32(epsilon),
            .read_valid(norm_read_valid), .read_ready(norm_read_ready), .read_index, .read_affine(norm_read_affine),
            .value_valid(phase == PROVIDE), .value_ready(norm_value_ready), .value_q16, .gamma_q16, .beta_q16,
            .output_valid(norm_out_valid), .output_ready(norm_out_ready), .output_index(result_index), .output_q16(result_q16),
            .done_valid(norm_done), .done_ready(phase == RUN), .done_error(norm_error), .saturated(norm_saturated)
        );
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            source <= 0;
            destination <= 0;
            gamma_scale_addr <= 0;
            beta_scale_addr <= 0;
            gamma_addr <= 0;
            beta_addr <= 0;
            active_affine <= 0;
            read_coefficients <= 0;
            affine_index <= 0;
            length <= 0;
            epsilon <= 0;
            scale_bits <= 0;
            scale_byte_index <= 0;
            value_q16 <= 0;
            gamma_q16 <= 0;
            beta_q16 <= 0;
            done_error <= 0;
            done_saturated <= 0;
        end else if (bad_transfer) begin
            done_error <= 1;
            phase <= DONE;
        end else begin
            case (phase)
                IDLE: if (start_valid) begin
                    {source, destination} <= {src_base, dst_base};
                    {gamma_scale_addr, beta_scale_addr, gamma_addr, beta_addr} <=
                       {gamma_scale_base, beta_scale_base, gamma_value_base, beta_value_base};
                    active_affine <= centered_affine;
                    length <= vector_length;
                    epsilon <= epsilon_q32;
                    scale_byte_index <= 0;
                    done_error <= bad_map;
                    done_saturated <= 0;
                    phase <= bad_map ? DONE : centered_affine ? READ_SCALE : LAUNCH;
                end
                READ_SCALE: if (rom_req_ready) phase <= WAIT_SCALE;
                WAIT_SCALE: if (rom_byte_valid) begin
                    scale_bits[8*scale_byte_index +: 8] <= rom_byte;
                    scale_byte_index <= scale_byte_index + 1'b1;
                    phase <= scale_byte_index == 3 ? CHECK_SCALE : READ_SCALE;
                end
                CHECK_SCALE: begin
                    done_error <= gamma_error || beta_error;
                    phase <= gamma_error || beta_error ? DONE : LAUNCH;
                end
                LAUNCH: if (norm_start_ready) phase <= RUN;
                RUN: begin
                    if (norm_done) begin
                        done_error <= norm_error;
                        done_saturated <= norm_saturated;
                        phase <= DONE;
                    end else if (mem_req_valid && mem_req_ready) begin
                        read_coefficients <= norm_read_affine;
                        affine_index <= read_index;
                        phase <= taking_write ? WAIT_STORE : WAIT_VALUE;
                    end
                end
                WAIT_VALUE: if (mem_resp_valid) begin
                    value_q16 <= mem_read_data;
                    phase <= read_coefficients ? READ_GAMMA : PROVIDE;
                end
                READ_GAMMA: if (rom_req_ready) phase <= WAIT_GAMMA;
                WAIT_GAMMA: if (rom_byte_valid) begin
                    gamma_q16 <= scale_code($signed(rom_byte), gamma_scale);
                    phase <= READ_BETA;
                end
                READ_BETA: if (rom_req_ready) phase <= WAIT_BETA;
                WAIT_BETA: if (rom_byte_valid) begin
                    beta_q16 <= scale_code($signed(rom_byte), beta_scale);
                    phase <= PROVIDE;
                end
                PROVIDE: if (norm_value_ready) phase <= RUN;
                WAIT_STORE: if (mem_resp_valid) phase <= RUN;
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
