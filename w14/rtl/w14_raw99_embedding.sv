// Read the tied embedding directly from the physical vocabulary and rank packets.
// One four-channel tile uses one multiply pipeline and four wide accumulators.
module w14_raw99_embedding (
    input  logic clk, reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic [11:0] token_id,
    input  logic [12:0] destination,
    output logic done_valid, done_error,
    input  logic done_ready,
    output logic [98:0] rom_want, rom_credit,
    output logic [98:0][11:0] rom_address,
    input  logic [98:0] rom_start, rom_valid,
    input  logic [98:0][31:0] rom_word,
    output logic mem_req_valid,
    input  logic mem_req_ready,
    output logic [12:0] mem_req_address,
    output logic [31:0] mem_req_data,
    input  logic mem_resp_valid,
    output logic mem_resp_ready,
    input  logic mem_resp_error
);
    typedef enum logic [3:0] {
        IDLE, VOCAB_SCALE, VOCAB_CODES, RANK_SCALE, RANK_WORD, ACCUMULATE,
        SCALE, SCALE_RESULT, WRITE, WAIT_WRITE, DONE
    } phase_t;
    phase_t phase;
    logic [11:0] token;
    logic [12:0] dst;
    logic waiting_rom;
    logic [3:0] vocab_word;
    logic [511:0] vocab;
    logic [23:0] vocab_scale;
    logic [6:0] rank;
    logic [5:0] tile;
    logic [1:0] lane;
    logic [31:0] coefficients;
    logic signed [28:0] factor;
    logic signed [3:0] vocab_code;
    logic signed [7:0] coefficient;
    logic signed [36:0] product;
    logic signed [3:0][42:0] sums;
    logic [6:0] bank;
    logic [11:0] address;
    logic request_rom;
    logic [31:0] response, ieee;
    logic [23:0] scale_q24;
    logic bad_scale;
    logic scaled_ready, scaled_valid;
    logic [71:0] scaled;
    logic signed [42:0] sum;
    logic [42:0] absolute_sum;
    logic [40:0] rounded;
    logic saturated;
    logic signed [31:0] raw_q16, result;
    wire [8:0] rank_packet = {rank, tile[5:4]};

    assign start_ready = !reset && phase == IDLE;
    assign done_valid = !reset && phase == DONE;
    assign mem_req_valid = !reset && phase == WRITE;
    assign mem_req_address = dst + {5'b0, tile, lane};
    assign mem_req_data = result;
    assign mem_resp_ready = !reset && phase == WAIT_WRITE;

    always_comb begin
        request_rom = 1;
        bank = 0;
        address = 0;
        case (phase)
            VOCAB_SCALE: begin
                bank = {4'd0, token[2:0]};
                address = 12'd1152 + {3'd0, token[11:3]};
            end
            VOCAB_CODES: begin
                bank = {1'b0, token[2:0], vocab_word[2:0]};
                address = {2'd0, token[11:3], vocab_word[3]};
            end
            RANK_SCALE: begin
                bank = {4'd0, rank[3:1]};
                address = 12'd1664 + {9'd0, rank[6:4]};
            end
            RANK_WORD: begin
                bank = {1'b0, rank_packet[2:0], tile[2:0]};
                address = 12'd1024 + {5'd0, rank_packet[8:3], tile[3]};
            end
            default: request_rom = 0;
        endcase
    end
    for (genvar index = 0; index < 99; index++) begin : read_bank
        assign rom_credit[index] = !reset && request_rom && bank == 7'(index);
        assign rom_want[index] = rom_credit[index] && !waiting_rom;
        assign rom_address[index] = address;
    end
    assign response = rom_word[bank];
    assign ieee = phase == VOCAB_SCALE ? response :
                  {16'd0, rank[0] ? response[31:16] : response[15:0]};
    w8_weight_scale_q24 convert_scale (
        .fp32(phase == VOCAB_SCALE), .ieee_bits(ieee), .scale_q24, .range_error(bad_scale)
    );
    assign vocab_code = $signed(vocab[{rank[6:1], ~rank[0], 2'b00} +: 4] ^ 4'h8);
    assign coefficient = $signed(coefficients[{lane, 3'b000} +: 8]);
    assign product = factor * coefficient;
    assign sum = $signed(sums[lane]);
    assign absolute_sum = sum[42] ? -$unsigned(sum) : $unsigned(sum);
    w14_folded_scale_multiply #(.A_LIMBS(3), .PRODUCT_BITS(72)) apply_vocab_scale (
        .clk, .reset, .input_valid(phase == SCALE), .input_ready(scaled_ready),
        .left({5'd0, absolute_sum}), .right(vocab_scale),
        .output_valid(scaled_valid), .output_ready(phase == SCALE_RESULT), .product(scaled)
    );
    wire round_up = scaled[31:0] > 32'h80000000 ||
                    (scaled[31:0] == 32'h80000000 && scaled[32]);
    assign rounded = {1'b0, scaled[71:32]} + {40'd0, round_up};
    assign saturated = rounded > (sum[42] ? 41'd2147483648 : 41'd2147483647);
    assign raw_q16 = sum[42] ? -$signed(rounded[31:0]) : $signed(rounded[31:0]);
    w8_q16_transport transport (.value(raw_q16), .transported(result));

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            waiting_rom <= 0;
            done_error <= 0;
        end else begin
            if (request_rom && !waiting_rom && rom_start[bank]) waiting_rom <= 1;
            if (waiting_rom && rom_valid[bank]) waiting_rom <= 0;
            case (phase)
                IDLE: if (start_valid) begin
                    token <= token_id;
                    dst <= destination;
                    vocab_word <= 0;
                    tile <= 0;
                    rank <= 0;
                    lane <= 0;
                    sums <= '0;
                    done_error <= destination > 13'd6912;
                    phase <= destination > 13'd6912 ? DONE : VOCAB_SCALE;
                end
                VOCAB_SCALE: if (waiting_rom && rom_valid[bank]) begin
                    vocab_scale <= scale_q24;
                    done_error <= bad_scale;
                    phase <= bad_scale ? DONE : VOCAB_CODES;
                end
                VOCAB_CODES: if (waiting_rom && rom_valid[bank]) begin
                    vocab[{vocab_word, 5'b0} +: 32] <= response;
                    vocab_word <= vocab_word + 1'b1;
                    if (&vocab_word) phase <= RANK_SCALE;
                end
                RANK_SCALE: if (waiting_rom && rom_valid[bank]) begin
                    factor <= vocab_code * $signed({1'b0, scale_q24});
                    done_error <= bad_scale;
                    phase <= bad_scale ? DONE : RANK_WORD;
                end
                RANK_WORD: if (waiting_rom && rom_valid[bank]) begin
                    coefficients <= response;
                    phase <= ACCUMULATE;
                end
                ACCUMULATE: begin
                    sums[lane] <= sum + {{6{product[36]}}, product};
                    lane <= lane + 1'b1;
                    if (&lane) begin
                        rank <= rank + 1'b1;
                        phase <= (&rank) ? SCALE : RANK_SCALE;
                    end
                end
                SCALE: if (scaled_ready) phase <= SCALE_RESULT;
                SCALE_RESULT: if (scaled_valid) begin
                    done_error <= saturated;
                    phase <= saturated ? DONE : WRITE;
                end
                WRITE: if (mem_req_ready) phase <= WAIT_WRITE;
                WAIT_WRITE: if (mem_resp_valid) begin
                    if (mem_resp_error) begin
                        done_error <= 1;
                        phase <= DONE;
                    end else if (&lane) begin
                        sums <= '0;
                        lane <= 0;
                        tile <= tile + 1'b1;
                        phase <= (&tile) ? DONE : RANK_SCALE;
                    end else begin
                        lane <= lane + 1'b1;
                        phase <= SCALE;
                    end
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
