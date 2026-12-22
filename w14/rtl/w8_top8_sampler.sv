module w8_top8_sampler (
    input  logic               clk,
    input  logic               reset,
    input  logic               seed_valid,
    output logic               seed_ready,
    input  logic [31:0]        seed,
    input  logic               start_valid,
    output logic               start_ready,

    input  logic               logit_valid,
    output logic               logit_ready,
    input  logic signed [31:0] logit_q16,
    input  logic [11:0]        logit_token,
    input  logic               logit_keep,
    input  logic               logit_last,

    output logic               lut_request_valid,
    input  logic               lut_request_ready,
    output logic [8:0]         lut_address,
    input  logic               lut_response_valid,
    output logic               lut_response_ready,
    input  logic [15:0]        lut_weight,

    output logic               sample_valid,
    input  logic               sample_ready,
    output logic [11:0]        sample_token,
    output logic               sample_empty
);
    typedef enum logic [3:0] {IDLE, COLLECT, CLASSIFY_FRAME, LUT_ADDRESS, LUT_REQUEST,
                              LUT_RESPONSE, BEGIN_DRAW, MULTIPLY_DIGIT, ACCUMULATE_DIGIT,
                              SELECT_RANK, SEND_RESULT} state_t;
    state_t state;
    logic [7:0] candidate_valid;
    logic signed [31:0] candidate_logit [0:7];
    logic [11:0] candidate_token [0:7];
    logic [15:0] weights [0:7];
    logic [7:0] advances;
    logic record_logit, begin_frame;
    logic [2:0] rank_index;
    logic [32:0] distance;
    logic [21:0] distance_steps;
    logic [18:0] total_weight;
    logic [31:0] rng_state, next_rng, rng_digits;
    logic [2:0] digit_index;
    logic [22:0] digit_product;
    logic [18:0] digit_carry, carry, selection;

    function automatic logic [31:0] next_random(input logic [31:0] value);
        logic [31:0] stepped;
        stepped = value ^ (value << 13);
        stepped = stepped ^ (stepped >> 17);
        next_random = stepped ^ (stepped << 5);
    endfunction

    assign start_ready = state == IDLE && !reset;
    assign seed_ready = start_ready;
    assign begin_frame = start_ready && start_valid;
    assign logit_ready = state == COLLECT && !reset;
    assign record_logit = logit_valid && logit_ready && logit_keep;
    assign lut_request_valid = state == LUT_REQUEST && !reset;
    assign lut_response_ready = state == LUT_RESPONSE && !reset;
    assign sample_valid = state == SEND_RESULT && !reset;
    assign next_rng = next_random(rng_state);
    assign distance_steps = 22'((distance + 33'd1024) >> 11);
    assign lut_address = (|distance_steps[21:9]) ? 9'd511 : distance_steps[8:0];
    assign digit_carry = 19'((digit_product + {4'b0, carry}) >> 4);

    // A strict logit comparison keeps ties in the order they arrived.
    for (genvar rank = 0; rank < 8; rank++) begin : top_rank
        assign advances[rank] = !candidate_valid[rank] || logit_q16 > candidate_logit[rank];
        if (rank == 0) begin : first_rank
            always_ff @(posedge clk) begin
                if (reset || begin_frame) candidate_valid[rank] <= 1'b0;
                else if (record_logit && advances[rank]) begin
                    candidate_valid[rank] <= 1'b1;
                    candidate_logit[rank] <= logit_q16;
                    candidate_token[rank] <= logit_token;
                end
            end
        end else begin : following_rank
            always_ff @(posedge clk) begin
                if (reset || begin_frame) candidate_valid[rank] <= 1'b0;
                else if (record_logit && advances[rank]) begin
                    if (advances[rank-1]) begin
                        candidate_valid[rank] <= candidate_valid[rank-1];
                        candidate_logit[rank] <= candidate_logit[rank-1];
                        candidate_token[rank] <= candidate_token[rank-1];
                    end else begin
                        candidate_valid[rank] <= 1'b1;
                        candidate_logit[rank] <= logit_q16;
                        candidate_token[rank] <= logit_token;
                    end
                end
            end
        end
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            state <= IDLE;
            rng_state <= 32'd1;
            rank_index <= '0;
            total_weight <= '0;
            sample_token <= '0;
            sample_empty <= 1'b0;
        end else begin
            if (seed_valid && seed_ready) rng_state <= seed == 0 ? 32'd1 : seed;
            case (state)
                IDLE: if (begin_frame) state <= COLLECT;
                COLLECT: if (logit_valid && logit_ready && logit_last) state <= CLASSIFY_FRAME;
                CLASSIFY_FRAME: begin
                    rank_index <= '0;
                    total_weight <= '0;
                    sample_empty <= !candidate_valid[0];
                    if (candidate_valid[0]) state <= LUT_ADDRESS;
                    else begin
                        sample_token <= '0;
                        state <= SEND_RESULT;
                    end
                end
                LUT_ADDRESS: begin
                    distance <= $signed({candidate_logit[0][31], candidate_logit[0]}) -
                                $signed({candidate_logit[rank_index][31], candidate_logit[rank_index]});
                    state <= LUT_REQUEST;
                end
                LUT_REQUEST: if (lut_request_ready) state <= LUT_RESPONSE;
                LUT_RESPONSE: if (lut_response_valid) begin
                    weights[rank_index] <= lut_weight;
                    total_weight <= total_weight + {3'b0, lut_weight};
                    rank_index <= rank_index + 1'b1;
                    if (&rank_index || !candidate_valid[rank_index + 3'd1]) state <= BEGIN_DRAW;
                    else state <= LUT_ADDRESS;
                end
                BEGIN_DRAW: begin
                    if (total_weight == 0) begin
                        sample_token <= candidate_token[0];
                        state <= SEND_RESULT;
                    end else begin
                        rng_state <= next_rng;
                        rng_digits <= next_rng;
                        digit_index <= '0;
                        carry <= '0;
                        state <= MULTIPLY_DIGIT;
                    end
                end
                MULTIPLY_DIGIT: begin
                    digit_product <= rng_digits[3:0] * total_weight;
                    state <= ACCUMULATE_DIGIT;
                end
                ACCUMULATE_DIGIT: begin
                    carry <= digit_carry;
                    rng_digits <= rng_digits >> 4;
                    digit_index <= digit_index + 1'b1;
                    if (&digit_index) begin
                        selection <= digit_carry;
                        rank_index <= '0;
                        state <= SELECT_RANK;
                    end else state <= MULTIPLY_DIGIT;
                end
                SELECT_RANK: begin
                    if (selection < {3'b0, weights[rank_index]}) begin
                        sample_token <= candidate_token[rank_index];
                        state <= SEND_RESULT;
                    end else begin
                        selection <= selection - {3'b0, weights[rank_index]};
                        rank_index <= rank_index + 1'b1;
                    end
                end
                SEND_RESULT: if (sample_ready) state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end
endmodule
