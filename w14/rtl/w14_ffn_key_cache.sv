// Store gain-applied keys once in SRAM and pack their activation in place.
// The caller owns this scratch span from acceptance through completion.
// The SRAM port returns one synchronous response per accepted request.
module w14_ffn_key_cache #(
    parameter int CHANNELS = 960,
    parameter int SRAM_WORDS = 7168,
    parameter bit STREAM_PACK = 0,
    parameter bit STREAM_QUANTIZER = 1,
    localparam int INDEX_BITS = $clog2(CHANNELS)
) (
    input  logic clk, reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic [13:0] scratch_base,
    input  logic key_valid,
    output logic key_ready,
    input  logic signed [31:0] key_q16,
    input  logic key_error,
    output logic done_valid,
    input  logic done_ready,
    output logic done_error, done_saturated,
    output logic [31:0] peak_q16,
    output logic mem_req_valid, mem_req_write,
    input  logic mem_req_ready,
    output logic [13:0] mem_addr,
    output logic [31:0] mem_write_data,
    input  logic mem_resp_valid, mem_resp_error,
    input  logic [31:0] mem_read_data,
    output logic mem_resp_ready,
    output logic mul_valid,
    input  logic mul_ready,
    output logic signed [31:0] mul_left, mul_right,
    input  logic product_valid,
    output logic product_ready,
    input  logic signed [67:0] product
);
    typedef enum logic [2:0] {IDLE, STORE, STORE_WAIT, START_PACK, PACK, DONE} phase_t;
    phase_t phase;
    logic [13:0] base;
    logic [INDEX_BITS-1:0] stored;
    logic signed [31:0] max_key;
    logic pending, pending_read, buffered, buffered_error, read_held;
    logic [31:0] buffered_word;
    logic pack_start_ready, pack_key_ready, pack_key_wanted, pack_done_valid, pack_error, pack_saturated;
    logic [INDEX_BITS-1:0] pack_key_index;
    logic pack_write_valid, pack_write_ready, pack_response_ready;
    logic [13:0] pack_write_addr;
    logic [31:0] pack_write_data;

    wire invalid_span = {1'b0, scratch_base} + 15'(CHANNELS) > 15'(SRAM_WORDS);
    wire store_request = phase == STORE && key_valid && !key_error;
    wire can_request = phase == PACK && !pending && !buffered;
    // An unoffered read yields to a packed write. Once offered, neither
    // a new packed write nor a packer abort can retract that read.
    wire can_write = phase == PACK && !pending && (STREAM_PACK || !buffered);
    wire write_request = can_write && pack_write_valid && !read_held;
    wire read_request = can_request && (read_held || (!pack_write_valid && pack_key_wanted));
    wire pack_done_ready = phase == PACK && (!STREAM_PACK || (!pending && !read_request));

    if (CHANNELS < 4 || CHANNELS > 2048 || CHANNELS % 4 != 0 || SRAM_WORDS < CHANNELS || SRAM_WORDS > 16384)
        initial $fatal(1, "FFN cache geometry lies outside the SRAM interface");

    assign start_ready = !reset && phase == IDLE;
    assign done_valid = !reset && phase == DONE;
    assign key_ready = !reset && phase == STORE && (key_error || mem_req_ready);
    assign mem_req_valid = !reset && (store_request || write_request || read_request);
    assign mem_req_write = store_request || write_request;
    assign mem_addr = store_request ? base + 14'(stored) :
                      write_request ? pack_write_addr : base + 14'(pack_key_index);
    assign mem_write_data = store_request ? key_q16 : write_request ? pack_write_data : '0;
    assign mem_resp_ready = !reset && (phase == STORE_WAIT ||
                            (phase == PACK && pending && (pending_read || pack_response_ready)));
    assign pack_write_ready = write_request && mem_req_ready;

    if (STREAM_PACK) begin : streaming_pack
        w14_ffn_activation_stream_sram #(.CHANNELS(CHANNELS), .STREAM_QUANTIZER(STREAM_QUANTIZER)) pack (
            .clk, .reset, .start_valid(phase == START_PACK), .start_ready(pack_start_ready),
            .destination(base), .start_key_max_q16(max_key),
            .key_valid(phase == PACK && buffered), .key_ready(pack_key_ready), .key_wanted(pack_key_wanted),
            .key_q16(buffered_word), .key_error(buffered_error), .key_index(pack_key_index),
            .done_valid(pack_done_valid), .done_ready(pack_done_ready), .done_error(pack_error),
            .done_saturated(pack_saturated), .peak_q16, .mul_valid, .mul_ready, .mul_left, .mul_right,
            .product_valid, .product_ready, .product,
            .mem_req_valid(pack_write_valid), .mem_req_ready(pack_write_ready), .mem_addr(pack_write_addr),
            .mem_data(pack_write_data), .mem_resp_valid(phase == PACK && pending && !pending_read && mem_resp_valid),
            .mem_resp_ready(pack_response_ready), .mem_resp_error
        );
    end else begin : legacy_pack
        assign pack_key_wanted = pack_key_ready;
        w8_ffn_activation_sram #(.CHANNELS(CHANNELS), .CACHED_KEY_MAX(1)) pack (
            .clk, .reset, .start_valid(phase == START_PACK), .start_ready(pack_start_ready),
            .destination(base), .start_key_max_q16(max_key), .replay_valid(), .replay_ready(1'b0),
            .key_valid(phase == PACK && buffered), .key_ready(pack_key_ready), .key_q16(buffered_word),
            .key_error(buffered_error), .key_index(pack_key_index), .done_valid(pack_done_valid),
            .done_ready(pack_done_ready), .done_error(pack_error), .done_saturated(pack_saturated),
            .peak_q16, .mul_valid, .mul_ready, .mul_left, .mul_right, .product_valid, .product_ready, .product,
            .mem_req_valid(pack_write_valid), .mem_req_ready(pack_write_ready), .mem_addr(pack_write_addr),
            .mem_data(pack_write_data), .mem_resp_valid(phase == PACK && pending && !pending_read && mem_resp_valid),
            .mem_resp_ready(pack_response_ready), .mem_resp_error
        );
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            base <= 0;
            stored <= 0;
            max_key <= 0;
            pending <= 0;
            pending_read <= 0;
            read_held <= 0;
            buffered <= 0;
            buffered_error <= 0;
            buffered_word <= 0;
            done_error <= 0;
            done_saturated <= 0;
        end else begin
            case (phase)
                IDLE: if (start_valid) begin
                    base <= scratch_base;
                    stored <= 0;
                    max_key <= 0;
                    done_error <= invalid_span;
                    done_saturated <= 0;
                    phase <= invalid_span ? DONE : STORE;
                end
                STORE: if (key_valid && key_ready) begin
                    if (key_error) begin
                        done_error <= 1;
                        phase <= DONE;
                    end else begin
                        if (key_q16 > max_key) max_key <= key_q16;
                        phase <= STORE_WAIT;
                    end
                end
                STORE_WAIT: if (mem_resp_valid) begin
                    done_error <= mem_resp_error;
                    if (mem_resp_error) phase <= DONE;
                    else if (stored == INDEX_BITS'(CHANNELS - 1)) phase <= START_PACK;
                    else begin
                        stored <= stored + 1'b1;
                        phase <= STORE;
                    end
                end
                START_PACK: if (pack_start_ready) phase <= PACK;
                PACK: begin
                    read_held <= read_request && !mem_req_ready;
                    if (mem_req_valid && mem_req_ready) begin
                        pending <= 1;
                        pending_read <= read_request;
                    end
                    if (mem_resp_valid && mem_resp_ready) begin
                        pending <= 0;
                        if (pending_read) begin
                            buffered <= 1;
                            buffered_word <= mem_read_data;
                            buffered_error <= mem_resp_error;
                        end
                    end
                    if (buffered && pack_key_ready) buffered <= 0;
                    if (pack_done_valid && pack_done_ready) begin
                        if (STREAM_PACK) buffered <= 0;
                        done_error <= pack_error;
                        done_saturated <= pack_saturated;
                        phase <= DONE;
                    end
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end

`ifndef SYNTHESIS
    assert property (@(posedge clk) disable iff (reset)
        mem_req_valid && !mem_req_ready |=>
        mem_req_valid && $stable({mem_req_write, mem_addr, mem_write_data}))
        else $fatal(1, "FFN cache changed an offered SRAM request");
`endif
endmodule
