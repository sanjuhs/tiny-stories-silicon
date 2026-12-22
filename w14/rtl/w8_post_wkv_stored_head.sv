// Feed the post-WKV blend from the committed, head-local R/K/V SRAM slices.
module w8_post_wkv_stored_head #(
    parameter int SRAM_BANKS = 16,
    parameter int R_BASE = 14667,
    parameter int K_BASE = 14683,
    parameter int V_BASE = 14699,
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

    output logic [3:0] channel_index,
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
    localparam logic [ADDR_BITS-1:0] R_ADDR = ADDR_BITS'(R_BASE);
    localparam logic [ADDR_BITS-1:0] K_ADDR = ADDR_BITS'(K_BASE);
    localparam logic [ADDR_BITS-1:0] V_ADDR = ADDR_BITS'(V_BASE);
    typedef enum logic [2:0] {IDLE, RUN, REQUEST_OPERAND, WAIT_OPERAND, OFFER_OPERAND, FAILED} phase_t;
    typedef enum logic [1:0] {LOAD_R, LOAD_K, LOAD_V} operand_t;
    phase_t phase;
    operand_t operand_kind;
    logic [ADDR_BITS-1:0] operand_address;
    logic [3:0] saved_channel;
    logic signed [31:0] r_q16, k_q16, v_q16;
    logic inner_ready, inner_done, inner_error, inner_saturated;
    logic inner_operand_ready, apply_phase;
    logic inner_mem_req, inner_mem_write, inner_mem_resp_ready;
    logic [ADDR_BITS-1:0] inner_mem_addr;
    logic [31:0] inner_mem_write_data;

    function automatic logic overlaps(
        input logic [ADDR_BITS-1:0] address,
        input logic [ADDR_BITS:0] length,
        input logic [ADDR_BITS-1:0] effective_address
    );
        return {1'b0, address} < {1'b0, effective_address} + (ADDR_BITS+1)'(16) &&
               {1'b0, effective_address} < {1'b0, address} + length;
    endfunction

    function automatic logic overlaps_effective(
        input logic [ADDR_BITS-1:0] address,
        input logic [ADDR_BITS:0] length
    );
        return overlaps(address, length, R_ADDR) || overlaps(address, length, K_ADDR) ||
               overlaps(address, length, V_ADDR);
    endfunction

    if (R_BASE < 0 || K_BASE < 0 || V_BASE < 0 ||
        R_BASE + 16 > SRAM_BANKS * 1024 || K_BASE + 16 > SRAM_BANKS * 1024 || V_BASE + 16 > SRAM_BANKS * 1024 ||
        (R_BASE < K_BASE + 16 && K_BASE < R_BASE + 16) ||
        (R_BASE < V_BASE + 16 && V_BASE < R_BASE + 16) ||
        (K_BASE < V_BASE + 16 && V_BASE < K_BASE + 16))
        initial $fatal(1, "Invalid head-local R/K/V SRAM slices");

    wire bad_map = overlaps_effective(raw_base, (ADDR_BITS+1)'(16)) ||
                   overlaps_effective(parameter_base, (ADDR_BITS+1)'(48)) ||
                   overlaps_effective(g2_base, (ADDR_BITS+1)'(16));
    wire inner_reset = reset || phase == FAILED;
    wire inner_memory = phase == RUN;

    assign start_ready = !reset && phase == IDLE && (bad_map || inner_ready);
    assign done_valid = !reset && (phase == FAILED || (phase == RUN && inner_done));
    assign done_error = phase == FAILED || (phase == RUN && inner_error);
    assign saturated = phase == RUN && inner_saturated;

    // operand_ready holds the inner feeder's coefficient response. While it waits
    // for operand_valid, the inner stage issues no SRAM transfers.
    assign mem_req_valid = !reset && (inner_memory ? inner_mem_req : phase == REQUEST_OPERAND);
    assign mem_resp_ready = !reset && (inner_memory ? inner_mem_resp_ready : phase == WAIT_OPERAND);
    assign mem_addr = inner_memory ? inner_mem_addr : operand_address;
    assign mem_write = inner_memory && inner_mem_write;
    assign mem_write_data = inner_mem_write_data;

    w8_post_wkv_mem_head #(.SRAM_BANKS(SRAM_BANKS)) inner (
        .clk, .reset(inner_reset), .start_valid(start_valid && start_ready && !bad_map), .start_ready(inner_ready),
        .head_index, .raw_base, .parameter_base, .g2_base, .rom_scale_bases, .rom_value_bases,
        .done_valid(inner_done), .done_ready(phase == RUN && done_ready), .done_error(inner_error),
        .saturated(inner_saturated),
        .norm_cancel, .norm_start_valid, .norm_start_ready, .norm_centered_affine, .norm_length, .norm_epsilon_q32,
        .norm_read_valid, .norm_read_ready, .norm_read_index, .norm_read_affine, .norm_value_valid, .norm_value_ready,
        .norm_value_q16, .norm_gamma_q16, .norm_beta_q16, .norm_output_valid, .norm_output_ready, .norm_output_index,
        .norm_output_q16, .norm_done_valid, .norm_done_ready, .norm_done_error, .norm_saturated,
        .operand_valid(phase == OFFER_OPERAND), .operand_ready(inner_operand_ready), .channel_index, .apply_phase,
        .receptance_q16(r_q16), .key_q16(k_q16), .value_q16(v_q16), .result_valid, .result_ready, .result_q16,
        .rom_valid, .rom_ready, .rom_address, .rom_byte_valid, .rom_byte_ready, .rom_byte, .rom_error,
        .mem_req_valid(inner_mem_req), .mem_req_ready(inner_memory && mem_req_ready), .mem_addr(inner_mem_addr),
        .mem_write(inner_mem_write), .mem_write_data(inner_mem_write_data),
        .mem_resp_valid(inner_memory && mem_resp_valid), .mem_resp_ready(inner_mem_resp_ready),
        .mem_resp_error, .mem_read_data, .mul_valid, .mul_ready, .mul_left, .mul_right,
        .product_valid, .product_ready, .product
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            operand_kind <= LOAD_R;
            operand_address <= 0;
            saved_channel <= 0;
            r_q16 <= 0;
            k_q16 <= 0;
            v_q16 <= 0;
        end else begin
            case (phase)
                IDLE: if (start_valid && start_ready) phase <= bad_map ? FAILED : RUN;
                RUN: begin
                    if (inner_done && done_ready) phase <= IDLE;
                    else if (inner_operand_ready) begin
                        saved_channel <= channel_index;
                        operand_kind <= apply_phase ? LOAD_V : LOAD_R;
                        operand_address <= (apply_phase ? V_ADDR : R_ADDR) + ADDR_BITS'(channel_index);
                        phase <= REQUEST_OPERAND;
                    end
                end
                REQUEST_OPERAND: if (mem_req_ready) phase <= WAIT_OPERAND;
                WAIT_OPERAND: if (mem_resp_valid) begin
                    if (mem_resp_error) phase <= FAILED;
                    else begin
                        phase <= OFFER_OPERAND;
                        case (operand_kind)
                            LOAD_R: begin
                                r_q16 <= mem_read_data;
                                operand_kind <= LOAD_K;
                                operand_address <= K_ADDR + ADDR_BITS'(saved_channel);
                                phase <= REQUEST_OPERAND;
                            end
                            LOAD_K: k_q16 <= mem_read_data;
                            LOAD_V: v_q16 <= mem_read_data;
                            default: phase <= FAILED;
                        endcase
                    end
                end
                OFFER_OPERAND: if (inner_operand_ready) phase <= RUN;
                FAILED: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
