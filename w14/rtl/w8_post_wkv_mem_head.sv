// Run one post-WKV head with frozen parameters read from ROM and caller-owned SRAM.
// The normalizer and signed multiplier are external shared services.
// raw_base and g2_base both address the selected head's 16-word slice.
module w8_post_wkv_mem_head #(
    parameter int SRAM_BANKS = 16,
    localparam int ADDR_BITS = 10 + $clog2(SRAM_BANKS)
) (
    input  logic clk,
    input  logic reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic [4:0] head_index,
    input  logic [ADDR_BITS-1:0] raw_base,
    input  logic [ADDR_BITS-1:0] parameter_base,
    input  logic [ADDR_BITS-1:0] g2_base,
    input  logic [2:0][17:0] rom_scale_bases,
    input  logic [2:0][17:0] rom_value_bases,
    output logic done_valid,
    input  logic done_ready,
    output logic done_error,
    output logic saturated,

    output logic norm_cancel,
    output logic norm_start_valid,
    input  logic norm_start_ready,
    output logic norm_centered_affine,
    output logic [8:0] norm_length,
    output logic [31:0] norm_epsilon_q32,
    input  logic norm_read_valid,
    output logic norm_read_ready,
    input  logic [8:0] norm_read_index,
    input  logic norm_read_affine,
    output logic norm_value_valid,
    input  logic norm_value_ready,
    output logic signed [31:0] norm_value_q16,
    output logic signed [31:0] norm_gamma_q16,
    output logic signed [31:0] norm_beta_q16,
    input  logic norm_output_valid,
    output logic norm_output_ready,
    input  logic [8:0] norm_output_index,
    input  logic signed [31:0] norm_output_q16,
    input  logic norm_done_valid,
    output logic norm_done_ready,
    input  logic norm_done_error,
    input  logic norm_saturated,

    input  logic operand_valid,
    output logic operand_ready,
    output logic [3:0] channel_index,
    output logic apply_phase,
    input  logic signed [31:0] receptance_q16,
    input  logic signed [31:0] key_q16,
    input  logic signed [31:0] value_q16,
    output logic result_valid,
    input  logic result_ready,
    output logic signed [31:0] result_q16,

    output logic rom_valid,
    input  logic rom_ready,
    output logic [17:0] rom_address,
    input  logic rom_byte_valid,
    output logic rom_byte_ready,
    input  logic [7:0] rom_byte,
    input  logic rom_error,
    output logic mem_req_valid,
    input  logic mem_req_ready,
    output logic [ADDR_BITS-1:0] mem_addr,
    output logic mem_write,
    output logic [31:0] mem_write_data,
    input  logic mem_resp_valid,
    output logic mem_resp_ready,
    input  logic mem_resp_error,
    input  logic [31:0] mem_read_data,
    output logic mul_valid,
    input  logic mul_ready,
    output logic signed [31:0] mul_left,
    output logic signed [31:0] mul_right,
    input  logic product_valid,
    output logic product_ready,
    input  logic signed [67:0] product
);
    typedef enum logic [2:0] {IDLE, WAIT_LOAD, START_POST, RUN, WAIT_DATA, REPORT} phase_t;
    phase_t phase;
    logic load_ready, load_done_valid, load_error;
    logic fetch_ready, fetch_value_valid, fetch_error, requested_norm;
    logic post_ready, post_channel_ready, post_done, post_error, post_saturated;
    wire choose_norm = norm_read_valid;
    wire valid_index = !choose_norm || norm_read_index < 16;
    wire run_fetch = phase == RUN && (choose_norm || post_channel_ready);
    wire fetched = phase == WAIT_DATA && fetch_value_valid;
    wire consume = fetched && (fetch_error || (requested_norm ? norm_value_ready : operand_valid && post_channel_ready));

    assign start_ready = !reset && phase == IDLE && load_ready;
    assign done_valid = !reset && phase == REPORT;
    assign norm_cancel = reset || (phase == REPORT && done_error);
    assign norm_read_ready = run_fetch && choose_norm && valid_index && fetch_ready;
    assign norm_value_valid = fetched && requested_norm && !fetch_error;
    assign operand_ready = fetched && !requested_norm && !fetch_error && post_channel_ready;

    w8_post_wkv_params_sram #(.SRAM_BANKS(SRAM_BANKS)) parameters (
        .clk, .reset, .load_valid(!reset && phase == IDLE && start_valid), .load_ready,
        .head_index, .raw_base, .parameter_base, .g2_base, .rom_scale_bases, .rom_value_bases,
        .load_done_valid, .load_done_ready(phase == WAIT_LOAD), .load_error,
        .read_valid(run_fetch && valid_index), .read_ready(fetch_ready),
        .read_kind(choose_norm ? {1'b0, norm_read_affine} : {1'b1, apply_phase}),
        .read_index(choose_norm ? norm_read_index[3:0] : channel_index),
        .value_valid(fetch_value_valid), .value_ready(consume), .value_q16(norm_value_q16),
        .gamma_q16(norm_gamma_q16), .beta_q16(norm_beta_q16), .value_error(fetch_error),
        .rom_valid, .rom_ready, .rom_address, .rom_byte_valid, .rom_byte_ready, .rom_byte, .rom_error,
        .mem_req_valid, .mem_req_ready, .mem_addr, .mem_write, .mem_write_data,
        .mem_resp_valid, .mem_resp_ready, .mem_resp_error, .mem_read_data
    );

    w8_post_wkv_head post (
        .clk, .reset(norm_cancel), .start_valid(phase == START_POST), .start_ready(post_ready),
        .norm_start_valid, .norm_start_ready, .norm_centered_affine, .norm_length, .norm_epsilon_q32,
        .norm_output_valid, .norm_output_ready, .norm_output_index, .norm_output_q16,
        .norm_done_valid, .norm_done_ready, .norm_done_error, .norm_saturated,
        .channel_valid(fetched && !requested_norm && !fetch_error && operand_valid),
        .channel_ready(post_channel_ready), .apply_phase, .channel_index,
        .receptance_q16, .key_q16, .bonus_weight_q16(norm_value_q16), .value_q16,
        .output_gate_q16(norm_value_q16), .result_valid, .result_ready, .result_q16,
        .done_valid(post_done), .done_ready(phase == RUN), .done_error(post_error), .saturated(post_saturated),
        .mul_valid, .mul_ready, .mul_left, .mul_right, .product_valid, .product_ready, .product
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            requested_norm <= 0;
            done_error <= 0;
            saturated <= 0;
        end else begin
            case (phase)
                IDLE: if (start_valid && start_ready) begin
                    done_error <= 0;
                    saturated <= 0;
                    phase <= WAIT_LOAD;
                end
                WAIT_LOAD: if (load_done_valid) begin
                    done_error <= load_error;
                    phase <= load_error ? REPORT : START_POST;
                end
                START_POST: if (post_ready) phase <= RUN;
                RUN: begin
                    if (post_done || (run_fetch && !valid_index)) begin
                        done_error <= post_error || (run_fetch && !valid_index);
                        saturated <= post_saturated;
                        phase <= REPORT;
                    end else if (run_fetch && fetch_ready) begin
                        requested_norm <= choose_norm;
                        phase <= WAIT_DATA;
                    end
                end
                WAIT_DATA: if (consume) begin
                    done_error <= fetch_error;
                    phase <= fetch_error ? REPORT : RUN;
                end
                REPORT: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
