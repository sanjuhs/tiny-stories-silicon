// Stream a block's live mixed activation to the FFN and add its results
// into the residual in SRAM. The FFN owns its separate in-place scratch.
module w14_ffn_sram_client (
    input  logic clk, reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic [12:0] mixed_base, residual_base,
    output logic ffn_start_valid,
    input  logic ffn_start_ready,
    output logic [31:0] key_peak_q16,
    output logic key_act_valid,
    input  logic key_act_ready,
    output logic [15:0][7:0] key_activation,
    input  logic ffn_result_valid, ffn_result_saturated,
    output logic ffn_result_ready,
    input  logic [7:0] ffn_result_row,
    input  logic signed [31:0] ffn_result_q16,
    input  logic ffn_done_valid, ffn_done_error, ffn_done_saturated,
    output logic ffn_done_ready,
    output logic done_valid, done_error,
    input  logic done_ready,
    output logic [61:0] pack_request,
    input  logic [2:0] pack_status,
    input  logic [15:0][7:0] pack_activation,
    input  logic [31:0] pack_peak,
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
    typedef enum logic [2:0] {IDLE, START_PACK, PACK, START_FFN, RUN_FFN, DONE} phase_t;
    typedef enum logic [1:0] {READ, READ_ACK, WRITE, WRITE_ACK} residual_phase_t;
    phase_t phase;
    residual_phase_t residual_phase;
    logic [12:0] saved_mixed, saved_residual;
    logic [10:0] key_beats;
    logic signed [31:0] residual_sum;
    logic pack_ready, pack_done, pack_error, failed_write;

    wire packing = phase == PACK;
    wire running = phase == RUN_FFN;
    wire store_active = running && residual_phase != READ;
    wire store_request = running && !failed_write && ffn_result_valid &&
                         (residual_phase == WRITE || residual_phase == READ);
    wire write_ack = running && residual_phase == WRITE_ACK && mem_resp_valid;
    wire signed [32:0] wide_sum = {mem_resp_data[31], mem_resp_data} + {ffn_result_q16[31], ffn_result_q16};
    wire sum_overflow = wide_sum[31] != wide_sum[32];
    wire signed [31:0] bounded_sum = sum_overflow ? (wide_sum[32] ? 32'sh80000000 : 32'sh7fffffff) : wide_sum[31:0];
    logic signed [31:0] transported_sum;

    assign start_ready = !reset && phase == IDLE;
    assign done_valid = !reset && phase == DONE;
    assign ffn_start_valid = !reset && phase == START_FFN;
    assign ffn_done_ready = !reset && running && !store_active;
    assign key_act_valid = !reset && running && key_beats < 11'd1920;
    assign ffn_result_ready = !reset && running && (failed_write || write_ack);
    assign mem_req_valid = !reset && store_request;
    assign mem_req_address = saved_residual + {5'b0, ffn_result_row};
    assign mem_req_write = running && residual_phase == WRITE;
    assign mem_req_data = residual_sum;
    assign mem_resp_ready = !reset && running && (residual_phase == READ_ACK || residual_phase == WRITE_ACK);
    assign pack_request = {phase == START_PACK, done_valid && done_ready, saved_mixed,
                           9'd256, 1'b0, 32'd0, key_beats[3:0], packing};
    assign {pack_ready, pack_done, pack_error} = pack_status;
    assign key_activation = pack_activation;
    assign key_peak_q16 = pack_peak;

    w8_q16_transport transport (.value(bounded_sum), .transported(transported_sum));

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            residual_phase <= READ;
            key_beats <= 0;
            failed_write <= 0;
            done_error <= 0;
        end else begin
            case (phase)
                IDLE: if (start_valid) begin
                    saved_mixed <= mixed_base;
                    saved_residual <= residual_base;
                    residual_phase <= READ;
                    key_beats <= 0;
                    failed_write <= 0;
                    done_error <= residual_base > 13'd6912;
                    phase <= residual_base > 13'd6912 ? DONE : START_PACK;
                end
                START_PACK: if (pack_ready) phase <= PACK;
                PACK: if (pack_done) begin
                    done_error <= pack_error;
                    phase <= pack_error ? DONE : START_FFN;
                end
                START_FFN: if (ffn_start_ready) phase <= RUN_FFN;
                RUN_FFN: begin
                    if (key_act_valid && key_act_ready) key_beats <= key_beats + 1'b1;
                    case (residual_phase)
                        READ: if (store_request && mem_req_ready) residual_phase <= READ_ACK;
                        READ_ACK: if (mem_resp_valid) begin
                            residual_sum <= transported_sum;
                            if (mem_resp_error || sum_overflow || ffn_result_saturated) begin
                                failed_write <= 1;
                                residual_phase <= READ;
                            end else residual_phase <= WRITE;
                        end
                        WRITE: if (store_request && mem_req_ready) residual_phase <= WRITE_ACK;
                        WRITE_ACK: if (mem_resp_valid) begin
                            if (mem_resp_error) failed_write <= 1;
                            residual_phase <= READ;
                        end
                    endcase
                    if (ffn_done_valid && ffn_done_ready) begin
                        done_error <= ffn_done_error || ffn_done_saturated || failed_write;
                        phase <= DONE;
                    end
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
