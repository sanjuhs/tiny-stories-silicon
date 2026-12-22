// The raw tied embedding is committed to scratch and normalized into residual.
module w14_embedding_stage #(
    parameter bit EXTERNAL_NORMALIZER = 0
) (
    input  logic clk, reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic [11:0] token_id,
    input  logic [12:0] scratch_base, residual_base,
    output logic done_valid, done_error,
    input  logic done_ready,
    output logic [98:0] embedding_want, embedding_credit,
    output logic [98:0][11:0] embedding_address,
    input  logic [98:0] embedding_start, embedding_valid,
    input  logic [98:0][31:0] embedding_word,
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
    input  logic [31:0] mem_resp_data,
    output logic [143:0] normalizer_request,
    input  logic [57:0] normalizer_response
);
    typedef enum logic [2:0] {IDLE, PROJECT, START_NORM, NORMALIZE, DONE} phase_t;
    phase_t phase;
    logic [12:0] saved_scratch, saved_residual;
    logic embed_ready, embed_done, embed_error;
    logic norm_ready, norm_done, norm_error, norm_saturated;
    logic embed_mem_valid, embed_mem_response, norm_mem_valid, norm_mem_write, norm_mem_response;
    logic [12:0] embed_mem_address, norm_mem_address;
    logic [31:0] embed_mem_data, norm_mem_data;
    logic [17:0] local_rom_address;
    wire projecting = phase == PROJECT;
    wire normalizing = phase == NORMALIZE;

    assign start_ready = !reset && phase == IDLE && embed_ready;
    assign done_valid = !reset && phase == DONE;
    assign rom_address = 21'd284328 + {3'b0, local_rom_address};
    assign mem_req_valid = projecting ? embed_mem_valid : normalizing && norm_mem_valid;
    assign mem_req_address = projecting ? embed_mem_address : norm_mem_address;
    assign mem_req_write = projecting || norm_mem_write;
    assign mem_req_data = projecting ? embed_mem_data : norm_mem_data;
    assign mem_resp_ready = projecting ? embed_mem_response : normalizing && norm_mem_response;

    w14_raw99_embedding project (
        .clk, .reset, .start_valid(start_valid && start_ready), .start_ready(embed_ready),
        .token_id, .destination(scratch_base), .done_valid(embed_done), .done_error(embed_error), .done_ready(projecting),
        .rom_want(embedding_want), .rom_credit(embedding_credit), .rom_address(embedding_address),
        .rom_start(embedding_start), .rom_valid(embedding_valid), .rom_word(embedding_word),
        .mem_req_valid(embed_mem_valid), .mem_req_ready(projecting && mem_req_ready),
        .mem_req_address(embed_mem_address), .mem_req_data(embed_mem_data),
        .mem_resp_valid(projecting && mem_resp_valid), .mem_resp_ready(embed_mem_response), .mem_resp_error
    );

    w8_layer_norm_sram #(.SRAM_BANKS(7), .EXTERNAL_NORMALIZER(EXTERNAL_NORMALIZER)) normalize (
        .clk, .reset, .start_valid(phase == START_NORM), .start_ready(norm_ready),
        .centered_affine(1'b1), .vector_length(9'd256), .epsilon_q32(32'd42950),
        .src_base(saved_scratch), .dst_base(saved_residual),
        .gamma_scale_base(18'd256), .beta_scale_base(18'd514),
        .gamma_value_base(18'd0), .beta_value_base(18'd258),
        .done_valid(norm_done), .done_ready(normalizing), .done_error(norm_error), .done_saturated(norm_saturated),
        .mem_req_valid(norm_mem_valid), .mem_req_ready(normalizing && mem_req_ready), .mem_addr(norm_mem_address),
        .mem_write(norm_mem_write), .mem_write_data(norm_mem_data), .mem_resp_valid(normalizing && mem_resp_valid),
        .mem_resp_ready(norm_mem_response), .mem_resp_error, .mem_read_data(mem_resp_data),
        .rom_req_valid, .rom_req_ready, .rom_address(local_rom_address), .rom_byte_valid, .rom_byte_ready,
        .rom_byte, .rom_byte_error, .normalizer_request, .normalizer_response
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            done_error <= 0;
        end else begin
            case (phase)
                IDLE: if (start_valid && start_ready) begin
                    saved_scratch <= scratch_base;
                    saved_residual <= residual_base;
                    done_error <= 0;
                    phase <= PROJECT;
                end
                PROJECT: if (embed_done) begin
                    done_error <= embed_error;
                    phase <= embed_error ? DONE : START_NORM;
                end
                START_NORM: if (norm_ready) phase <= NORMALIZE;
                NORMALIZE: if (norm_done) begin
                    done_error <= norm_error || norm_saturated;
                    phase <= DONE;
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
