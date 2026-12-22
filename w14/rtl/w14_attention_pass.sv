// Run one frozen W14 attention pass on the shared matrix, ROM and SRAM ports.
module w14_attention_pass (
    input  logic clk, reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic [2:0] block_index,
    input  logic [12:0] state_base,
    input  logic q5_state,
    output logic done_valid, done_error,
    input  logic done_ready,
    output logic mix_start, mix_commit,
    input  logic mix_ready, mix_done, mix_error,
    output logic mix_done_ready,
    output logic [2:0] mix_index,
    output logic [12:0] mix_destination,
    output logic [12:0] mix_normalized_base,
    output logic mix_reuse_normalized,
    output logic matrix_start, matrix_head_window, matrix_source_packed,
    input  logic matrix_ready, matrix_done, matrix_error,
    output logic matrix_done_ready,
    output logic [2:0] matrix_block,
    output logic [3:0] matrix_index, matrix_head_index,
    output logic [12:0] matrix_source, matrix_destination,
    output logic [31:0] matrix_source_peak_q16,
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
    output logic [31:0] mem_req_data, mem_req_enable,
    input  logic mem_resp_valid,
    output logic mem_resp_ready,
    input  logic mem_resp_error,
    input  logic [31:0] mem_resp_data
);
    localparam logic [12:0] RESIDUAL = 13'd5511, SCRATCH = 13'd5767;
    localparam logic [12:0] RECEPTANCE = 13'd6023, KEY = 13'd6279, VALUE = 13'd6535;
    localparam logic [12:0] W_CACHE = 13'd6791, A_CACHE = 13'd6799, V_CACHE = 13'd6807, G_CACHE = 13'd6815;
    localparam logic [12:0] NARROW = 13'd6831, G2 = 13'd6879;
    localparam logic [12:0] W2 = SCRATCH + 13'd96, A2 = SCRATCH + 13'd112;
    localparam logic [12:0] V2 = SCRATCH + 13'd128, FIRST = SCRATCH + 13'd144;

    typedef enum logic [4:0] {
        IDLE, START_MIX, MIX, START_PREFIX, PREFIX, START_CACHE, CACHE, START_FIRST, FIRST_VALUE,
        START_WINDOW, WINDOW, START_HEAD, HEAD, START_POST, POST, START_OUTPUT, OUTPUT,
        READ_PROJECTION, GET_PROJECTION, READ_RESIDUAL, GET_RESIDUAL, WRITE_RESIDUAL, ACK_RESIDUAL, DONE
    } phase_t;
    phase_t phase /* verilator public_flat_rd */;
    typedef enum logic [2:0] {R_PRE, K_PRE, V_PRE, W_NARROW, A_NARROW, V_NARROW, G_NARROW} prefix_t;
    prefix_t prefix;
    typedef enum logic [1:0] {W_WINDOW, A_WINDOW, V_WINDOW, G_WINDOW} window_t;
    window_t window;

    logic [2:0] block_number /* verilator public_flat_rd */;
    logic q5, first_pass;
    logic [3:0] head_index /* verilator public_flat_rd */;
    logic [12:0] head_state;
    logic [3:0][31:0] narrow_peaks;
    logic cache_ready, cache_done, cache_error;
    logic [31:0] cache_peak;
    logic [12:0] cache_destination;
    logic [1:0] cache_operation;
    logic first_ready, first_done, first_error;
    logic head_ready, head_done, head_error, head_valid;
    logic [3:0] head_row;
    logic signed [31:0] head_q16;
    logic post_ready, post_done, post_error, post_valid;
    logic [3:0] post_row;
    logic signed [31:0] post_q16;
    logic [143:0] head_norm, post_norm;
    logic [6:0][12:0] head_inputs;
    logic [4:0] mem_request, request_ready, request_write, response, response_ready;
    logic [4:0][12:0] request_address;
    logic [4:0][31:0] request_data;
    logic shared_error;
    logic [31:0] shared_data;
    logic [2:0] read_request, read_ready, read_response, read_response_ready;
    logic [2:0][20:0] read_address;
    logic writer_queued, writer_pending, writer_error;
    logic [12:0] writer_address;
    logic [31:0] writer_data;
    logic [7:0] output_index;
    logic signed [31:0] output_projection, residual_update, transported_residual;
    wire [12:0] r_head = RECEPTANCE + {5'd0, head_index, 4'd0};
    wire [12:0] k_head = KEY + {5'd0, head_index, 4'd0};
    wire [12:0] v_head = VALUE + {5'd0, head_index, 4'd0};
    wire [12:0] stride = q5 ? 13'd48 : 13'd56;
    wire head_active = phase == START_HEAD || phase == HEAD;
    wire post_active = phase == START_POST || phase == POST;
    wire writer_active = phase == HEAD || phase == POST;
    wire writer_idle = !writer_queued && !writer_pending;
    wire writer_response = writer_active && writer_pending && response[4];
    wire writer_ready = writer_active && (writer_error || (writer_response && !shared_error));
    wire writer_abort = writer_error || (writer_response && shared_error);
    wire writer_offer = phase == HEAD ? head_valid : phase == POST && post_valid;
    wire [3:0] writer_row = phase == HEAD ? head_row : post_row;
    wire signed [31:0] writer_value = phase == HEAD ? head_q16 : post_q16;
    wire signed [32:0] residual_sum = 33'($signed(shared_data)) + 33'(output_projection);
    wire residual_range = residual_sum[32] != residual_sum[31];
    wire [1:0] cache_index = 2'(prefix - W_NARROW);

    assign start_ready = !reset && phase == IDLE;
    assign done_valid = !reset && phase == DONE;
    assign mix_start = !reset && phase == START_MIX;
    assign mix_commit = prefix == V_PRE || prefix == V_NARROW;
    assign mix_done_ready = !reset && phase == MIX;
    assign mix_destination = SCRATCH;
    // VALUE remains free during the other prefixes. The final projection
    // takes its input from SCRATCH and replaces the cached normalization.
    assign mix_normalized_base = VALUE;
    assign mix_reuse_normalized = prefix != W_NARROW;
    assign matrix_start = !reset && (phase == START_PREFIX || phase == START_WINDOW || phase == START_OUTPUT);
    assign matrix_done_ready = !reset && (phase == PREFIX || phase == WINDOW || phase == OUTPUT);
    assign matrix_block = block_number;
    assign matrix_head_index = head_index;
    assign matrix_head_window = phase == START_WINDOW || phase == WINDOW;
    assign matrix_source_packed = matrix_head_window;
    assign matrix_source_peak_q16 = narrow_peaks[window];
    assign normalizer_request[143] = head_active ? head_norm[143] : post_norm[143];
    assign normalizer_request[142] = head_active ? head_norm[142] : post_norm[142];
    assign normalizer_request[141:0] = head_active ? head_norm[141:0] : post_norm[141:0];
    assign head_inputs = {FIRST, V2, A2, W2, v_head, k_head, r_head};

    always_comb begin
        cache_destination = W_CACHE;
        cache_operation = 0;
        case (prefix)
            W_NARROW: begin cache_destination = W_CACHE; cache_operation = 1; end
            A_NARROW: cache_destination = A_CACHE;
            V_NARROW: cache_destination = V_CACHE;
            G_NARROW: begin cache_destination = G_CACHE; cache_operation = 2; end
            default: begin end
        endcase
        case (prefix)
            R_PRE:     mix_index = 0;
            K_PRE:     mix_index = 2;
            V_PRE:     mix_index = 3;
            W_NARROW:  mix_index = 1;
            A_NARROW:  mix_index = 4;
            V_NARROW:  mix_index = 3;
            default:   mix_index = 5;
        endcase
        matrix_source = SCRATCH;
        matrix_destination = NARROW;
        matrix_index = 0;
        if (matrix_head_window) begin
            case (window)
                W_WINDOW: begin matrix_index = 5;  matrix_source = W_CACHE; matrix_destination = W2; end
                A_WINDOW: begin matrix_index = 7;  matrix_source = A_CACHE; matrix_destination = A2; end
                V_WINDOW: begin matrix_index = 9;  matrix_source = V_CACHE; matrix_destination = V2; end
                G_WINDOW: begin matrix_index = 11; matrix_source = G_CACHE; matrix_destination = G2; end
            endcase
        end else if (phase == START_OUTPUT || phase == OUTPUT) begin
            matrix_index = 3;
            matrix_source = RECEPTANCE;
            matrix_destination = SCRATCH;
        end else begin
            case (prefix)
                R_PRE:     begin matrix_index = 0; matrix_destination = RECEPTANCE; end
                K_PRE:     begin matrix_index = 1; matrix_destination = KEY; end
                V_PRE:     begin matrix_index = 2; matrix_destination = VALUE; end
                W_NARROW:  matrix_index = 4;
                A_NARROW:  matrix_index = 6;
                V_NARROW:  matrix_index = 8;
                G_NARROW:  matrix_index = 10;
                default:   begin end
            endcase
        end
    end

    w14_attention_narrow_cache cache (
        .clk, .reset, .start_valid(phase == START_CACHE), .start_ready(cache_ready),
        .operation(cache_operation), .channels(prefix == G_NARROW ? 7'd64 : 7'd32),
        .source_base(NARROW), .packed_base(cache_destination), .peak_q16(cache_peak),
        .done_valid(cache_done), .done_error(cache_error), .done_ready(phase == CACHE),
        .rom_req_valid(read_request[0]), .rom_req_ready(read_ready[0]), .rom_address(read_address[0]),
        .rom_byte_valid(read_response[0]), .rom_byte_ready(read_response_ready[0]), .rom_byte, .rom_byte_error,
        .mem_req_valid(mem_request[0]), .mem_req_ready(request_ready[0]), .mem_req_address(request_address[0]),
        .mem_req_write(request_write[0]), .mem_req_data(request_data[0]), .mem_resp_valid(response[0]),
        .mem_resp_ready(response_ready[0]), .mem_resp_error(shared_error), .mem_resp_data(shared_data)
    );

    w14_first_value_client first_value (
        .clk, .reset, .start_valid(phase == START_FIRST), .start_ready(first_ready), .store_frame(first_pass),
        .head_index, .vector_base(first_pass ? VALUE : FIRST),
        .done_valid(first_done), .done_error(first_error), .done_ready(phase == FIRST_VALUE),
        .mem_req_valid(mem_request[1]), .mem_req_ready(request_ready[1]), .mem_req_address(request_address[1]),
        .mem_req_write(request_write[1]), .mem_req_data(request_data[1]), .mem_resp_valid(response[1]),
        .mem_resp_ready(response_ready[1]), .mem_resp_error(shared_error), .mem_resp_data(shared_data)
    );

    w14_projected_attention_head #(.EXTERNAL_NORMALIZER(1'b1), .STORE_EFFECTIVE(1'b1)) recurrence (
        .clk, .reset, .abort(phase == HEAD && writer_abort), .start_valid(phase == START_HEAD), .start_ready(head_ready),
        .block_index(block_number), .head_index, .projection_bases(head_inputs), .state_base(head_state), .scratch_base(SCRATCH),
        .projection_valid(head_valid), .projection_ready(phase == HEAD && writer_ready),
        .projection_index(head_row), .projection_q16(head_q16), .done_valid(head_done), .done_error(head_error),
        .done_ready(phase == HEAD && writer_idle), .normalizer_request(head_norm), .normalizer_response,
        .rom_req_valid(read_request[1]), .rom_req_ready(read_ready[1]), .rom_address(read_address[1]),
        .rom_byte_valid(read_response[1]), .rom_byte_ready(read_response_ready[1]), .rom_byte, .rom_byte_error,
        .mem_req_valid(mem_request[2]), .mem_req_ready(request_ready[2]), .mem_req_address(request_address[2]),
        .mem_req_write(request_write[2]), .mem_req_data(request_data[2]), .mem_resp_valid(response[2]),
        .mem_resp_ready(response_ready[2]), .mem_resp_error(shared_error), .mem_resp_data(shared_data)
    );

    w14_attention_post_head #(.EXTERNAL_NORMALIZER(1'b1)) post (
        .clk, .reset, .start_valid(phase == START_POST), .start_ready(post_ready),
        .block_index(block_number), .head_index, .raw_base(r_head), .parameter_base(SCRATCH), .g2_base(G2),
        .result_valid(post_valid), .result_ready(phase == POST && writer_ready),
        .result_index(post_row), .result_q16(post_q16), .done_valid(post_done), .done_error(post_error),
        .done_ready(phase == POST && writer_idle), .normalizer_request(post_norm), .normalizer_response,
        .rom_req_valid(read_request[2]), .rom_req_ready(read_ready[2]), .rom_address(read_address[2]),
        .rom_byte_valid(read_response[2]), .rom_byte_ready(read_response_ready[2]), .rom_byte, .rom_byte_error,
        .mem_req_valid(mem_request[3]), .mem_req_ready(request_ready[3]), .mem_req_address(request_address[3]),
        .mem_req_write(request_write[3]), .mem_req_data(request_data[3]), .mem_resp_valid(response[3]),
        .mem_resp_ready(response_ready[3]), .mem_resp_error(shared_error), .mem_resp_data(shared_data)
    );

    wire [1:0] rom_owner = head_active ? 2'd1 : post_active ? 2'd2 : 2'd0;
    assign rom_req_valid = read_request[rom_owner];
    assign rom_address = read_address[rom_owner];
    assign rom_byte_ready = read_response_ready[rom_owner];
    for (genvar client = 0; client < 3; client++) begin : rom_handshakes
        assign read_ready[client] = rom_owner == 2'(client) && rom_req_ready;
        assign read_response[client] = rom_owner == 2'(client) && rom_byte_valid;
    end

    always_comb begin
        mem_request[4] = 0;
        request_address[4] = writer_address;
        request_write[4] = 0;
        request_data[4] = writer_data;
        response_ready[4] = 0;
        case (phase)
            HEAD, POST: begin
                mem_request[4] = writer_queued;
                request_write[4] = 1;
                response_ready[4] = writer_pending;
            end
            READ_PROJECTION, READ_RESIDUAL: begin
                mem_request[4] = 1;
                request_address[4] = (phase == READ_PROJECTION ? SCRATCH : RESIDUAL) + 13'(output_index);
            end
            WRITE_RESIDUAL: begin
                mem_request[4] = 1;
                request_address[4] = RESIDUAL + 13'(output_index);
                request_write[4] = 1;
                request_data[4] = transported_residual;
            end
            GET_PROJECTION, GET_RESIDUAL, ACK_RESIDUAL: response_ready[4] = 1;
            default: begin end
        endcase
    end

    w8_q16_transport residual_boundary (.value(residual_update), .transported(transported_residual));
    w8_sram_arbiter #(.CLIENTS(5), .ADDR_BITS(13)) memory (
        .clk, .reset, .req_valid(mem_request), .req_ready(request_ready), .req_address(request_address),
        .req_write(request_write), .req_data(request_data), .req_enable('1), .resp_valid(response),
        .resp_ready(response_ready), .resp_error(shared_error), .resp_data(shared_data),
        .mem_req_valid, .mem_req_ready, .mem_req_address, .mem_req_write, .mem_req_data, .mem_req_enable,
        .mem_resp_valid, .mem_resp_ready, .mem_resp_error, .mem_resp_data
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            done_error <= 0;
            writer_queued <= 0;
            writer_pending <= 0;
            writer_error <= 0;
        end else begin
            if (writer_active && writer_offer && writer_idle && !writer_error) begin
                writer_address <= r_head + 13'(writer_row);
                writer_data <= writer_value;
                writer_queued <= 1;
            end
            if (writer_active && mem_request[4] && request_ready[4]) begin
                writer_queued <= 0;
                writer_pending <= 1;
            end
            if (writer_response) begin
                writer_pending <= 0;
                if (shared_error) writer_error <= 1;
            end
            case (phase)
                IDLE: if (start_valid) begin
                    block_number <= block_index;
                    first_pass <= block_index == 0;
                    head_state <= state_base;
                    q5 <= q5_state;
                    head_index <= 0;
                    output_index <= 0;
                    prefix <= W_NARROW;
                    window <= W_WINDOW;
                    done_error <= block_index >= 6;
                    writer_error <= 0;
                    phase <= block_index >= 6 ? DONE : START_MIX;
                end
                START_MIX: if (mix_ready) phase <= MIX;
                MIX: if (mix_done) begin
                    done_error <= mix_error;
                    phase <= mix_error ? DONE : START_PREFIX;
                end
                START_PREFIX: if (matrix_ready) phase <= PREFIX;
                PREFIX: if (matrix_done) begin
                    done_error <= matrix_error;
                    if (matrix_error) phase <= DONE;
                    else case (prefix)
                        R_PRE: begin
                            prefix <= K_PRE;
                            phase <= START_MIX;
                        end
                        K_PRE: begin
                            prefix <= first_pass ? V_PRE : V_NARROW;
                            phase <= START_MIX;
                        end
                        V_PRE: phase <= first_pass ? START_FIRST : START_WINDOW;
                        default: phase <= START_CACHE;
                    endcase
                end
                START_CACHE: if (cache_ready) phase <= CACHE;
                CACHE: if (cache_done) begin
                    narrow_peaks[cache_index] <= cache_peak;
                    done_error <= cache_error;
                    if (cache_error) phase <= DONE;
                    else case (prefix)
                        W_NARROW: begin
                            prefix <= A_NARROW;
                            phase <= START_MIX;
                        end
                        A_NARROW: begin
                            prefix <= G_NARROW;
                            phase <= START_MIX;
                        end
                        G_NARROW: begin
                            prefix <= R_PRE;
                            phase <= START_MIX;
                        end
                        V_NARROW: begin
                            // Both V projections use the same mixed vector.
                            prefix <= V_PRE;
                            phase <= START_PREFIX;
                        end
                        default: phase <= DONE;
                    endcase
                end
                START_FIRST: if (first_ready) phase <= FIRST_VALUE;
                FIRST_VALUE: if (first_done) begin
                    done_error <= first_error;
                    phase <= first_error ? DONE : first_pass ? START_WINDOW : START_HEAD;
                end
                START_WINDOW: if (matrix_ready) phase <= WINDOW;
                WINDOW: if (matrix_done) begin
                    done_error <= matrix_error;
                    if (matrix_error) phase <= DONE;
                    else if (window == G_WINDOW) phase <= first_pass ? START_HEAD : START_FIRST;
                    else begin
                        window <= first_pass && window == A_WINDOW ? G_WINDOW : window_t'(window + 1'b1);
                        phase <= START_WINDOW;
                    end
                end
                START_HEAD: if (head_ready) phase <= HEAD;
                HEAD: if (head_done && writer_idle) begin
                    done_error <= head_error || writer_error;
                    phase <= head_error || writer_error ? DONE : START_POST;
                end
                START_POST: if (post_ready) phase <= POST;
                POST: if (post_done && writer_idle) begin
                    done_error <= post_error || writer_error;
                    if (post_error || writer_error) phase <= DONE;
                    else if (&head_index) phase <= START_OUTPUT;
                    else begin
                        head_index <= head_index + 1'b1;
                        head_state <= head_state + stride;
                        window <= W_WINDOW;
                        phase <= START_WINDOW;
                    end
                end
                START_OUTPUT: if (matrix_ready) phase <= OUTPUT;
                OUTPUT: if (matrix_done) begin
                    done_error <= matrix_error;
                    phase <= matrix_error ? DONE : READ_PROJECTION;
                end
                READ_PROJECTION: if (request_ready[4]) phase <= GET_PROJECTION;
                GET_PROJECTION: if (response[4]) begin
                    output_projection <= shared_data;
                    done_error <= shared_error;
                    phase <= shared_error ? DONE : READ_RESIDUAL;
                end
                READ_RESIDUAL: if (request_ready[4]) phase <= GET_RESIDUAL;
                GET_RESIDUAL: if (response[4]) begin
                    residual_update <= residual_sum[31:0];
                    done_error <= shared_error || residual_range;
                    phase <= shared_error || residual_range ? DONE : WRITE_RESIDUAL;
                end
                WRITE_RESIDUAL: if (request_ready[4]) phase <= ACK_RESIDUAL;
                ACK_RESIDUAL: if (response[4]) begin
                    done_error <= shared_error;
                    output_index <= output_index + 1'b1;
                    phase <= shared_error || (&output_index) ? DONE : READ_PROJECTION;
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
