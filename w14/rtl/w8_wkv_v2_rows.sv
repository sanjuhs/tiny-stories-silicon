// Four product lanes with two row contexts. Locked dot and update bursts
// allow each arithmetic path to share its wide intermediate registers.
module w8_wkv_v2_rows #(
    parameter bit CACHE_COEFFICIENTS = 1,
    parameter bit FAST_FINISH = 0,
    parameter bit EARLY_BURST = 0,
    parameter bit COEFFICIENT_QUARTET = 0,
    parameter bit EXTERNAL_ESCAPE = 0,
    parameter bit PAIRED_FINISH = 0,
    parameter bit HOLD_ESCAPE_INPUT = 0,
    parameter bit SHARE_MATRIX_PRODUCTS = 0,
    parameter int FAST_OPERAND_BITS = 22,
    parameter bit EARLY_ROW_SCHEDULING = 0,
    parameter bit GROUPED_FINAL_ADD = 0
) (
    input  logic clk,
    input  logic reset,
    input  logic config_valid,
    output logic config_ready,
    input  logic [2:0] config_vector,
    input  logic [3:0] config_column,
    input  logic signed [31:0] config_value,
    input  logic [4:0][15:0][31:0] stable_coefficients,
    output logic coefficient_need,
    output logic [2:0] coefficient_plane,
    output logic [1:0] coefficient_quarter,
    input  logic coefficient_valid,
    input  logic [3:0][31:0] coefficient_words,
    input  logic row_valid,
    output logic row_ready,
    input  logic [15:0][31:0] old_row,
    input  logic signed [31:0] row_value,
    output logic out_valid,
    input  logic out_ready,
    output logic [15:0][31:0] new_row,
    output logic signed [31:0] projection,
    output logic fallback_product_group,
    output logic wide_request,
    input  logic wide_request_ready,
    output logic signed [31:0] wide_left, wide_right,
    input  logic wide_response_valid,
    output logic wide_response_ready,
    input  logic signed [67:0] wide_response,
    input  logic matrix_active,
    input  logic matrix_valid,
    output logic matrix_ready,
    input  logic matrix_last,
    input  logic [3:0][31:0] matrix_activation,
    input  logic [3:0][7:0] matrix_weight,
    output logic matrix_products_valid,
    output logic matrix_products_last,
    output logic [3:0][39:0] matrix_products
);
    typedef logic signed [31:0] q16_t;
    typedef logic [67:0] wide_t;
    typedef enum logic [2:0] {DOT_A, DECAY, VALUE, TRANSITION, DOT_R, MATRIX} op_t;
    typedef enum logic [2:0] {EMPTY, NEED_A, RUN_A, NEED_UPDATE, RUN_UPDATE, NEED_R, RUN_R, DONE} row_phase_t;
    typedef enum logic [1:0] {DELTA_BURST, UPDATE_BURST, PROJECTION_BURST} burst_t;
    typedef struct packed {
        op_t op;
        logic [1:0] quarter;
        logic slot;
    } tag_t;

    row_phase_t state [0:1], dispatch_phase [0:1];
    burst_t burst;
    q16_t coefficient [0:4][0:15];
    q16_t state_words [0:1][0:15];
    q16_t value [0:1], delta [0:1], projected [0:1];
    logic allocate, retire, chosen, choose_valid, active, active_slot;
    logic [1:0] quarter, term;
    logic [2:0] coeff_plane;
    op_t operation;
    logic dispatch, dispatch_last, choose_next, launch_valid, launch_ready;
    tag_t launch_tag, prod_tag, dot_tag, delta_tag, update_tag;
    logic prod_valid, product_valid, product_ready, product_escape, dot_valid, update_valid;
    tag_t product_tag;
    logic [3:0][31:0] product_left, product_right;
    logic [3:0][31:0] left, right;
    logic [3:0][63:0] raw_product;
    logic [3:0][67:0] signed_terms;
    wide_t group_sum, group_carry, dot_sum, dot_carry, result_sum, result_carry, resolved_dot;
    q16_t rounded_dot;
    logic [3:0][31:0] rounded_update;
    logic [3:0][67:0] update_sum, update_carry;

    // A pending configuration request blocks new rows while accepted rows
    // drain. Keep valid and the write payload stable through ready.
    // With no internal cache, the external coefficient store may use this
    // handshake as its write enable. Only planes 0 through 4 are legal.
    // A supplied full plane must be stable until all rows are retired.
    wire rows_empty = state[0] == EMPTY && state[1] == EMPTY;
    assign config_ready = !reset && rows_empty && !(SHARE_MATRIX_PRODUCTS && matrix_active);
    wire retire_row = out_valid && out_ready;
    wire recycle_row = EARLY_ROW_SCHEDULING && retire_row && allocate == retire;
    assign row_ready = !reset && !config_valid && (state[allocate] == EMPTY || recycle_row) &&
                       !(SHARE_MATRIX_PRODUCTS && matrix_active);
    assign out_valid = !reset && state[retire] == DONE;
    assign projection = projected[retire];
    assign coefficient_need = COEFFICIENT_QUARTET && !reset && active && (!launch_valid || launch_ready);
    assign coefficient_plane = COEFFICIENT_QUARTET ? coeff_plane : 3'b0;
    assign coefficient_quarter = COEFFICIENT_QUARTET ? quarter : 2'b0;
    assign dispatch = active && (!launch_valid || launch_ready) && (!COEFFICIENT_QUARTET || coefficient_valid);
    assign dispatch_last = dispatch && quarter == 3 && (burst != UPDATE_BURST || term == 2);
    assign choose_next = choose_valid && (!active || (EARLY_BURST && dispatch_last));

`ifdef W8_WKV_PROTOCOL_CHECKS
    always_ff @(posedge clk)
        if (config_valid && config_ready && config_vector >= 3'd5)
            $fatal(1, "The WKV configuration plane must be in 0 through 4");
`endif

    if (CACHE_COEFFICIENTS) begin : configured
        for (genvar vector = 0; vector < 5; vector++) begin : plane
            for (genvar column = 0; column < 16; column++) begin : word
                always_ff @(posedge clk)
                    if (config_valid && config_ready && config_vector == 3'(vector) && config_column == 4'(column))
                        coefficient[vector][column] <= config_value;
            end
        end
    end else begin : supplied
        for (genvar vector = 0; vector < 5; vector++) begin : plane
            for (genvar column = 0; column < 16; column++) begin : word
                assign coefficient[vector][column] = stable_coefficients[vector][column];
            end
        end
    end

    for (genvar column = 0; column < 16; column++) begin : state_column
        assign new_row[column] = state_words[retire][column];
        for (genvar context_slot = 0; context_slot < 2; context_slot++) begin : word
            always_ff @(posedge clk) begin
                if (row_valid && row_ready && allocate == 1'(context_slot))
                    state_words[context_slot][column] <= old_row[column];
                else if (update_valid && update_tag.slot == 1'(context_slot) && update_tag.quarter == 2'(column / 4))
                    state_words[context_slot][column] <= rounded_update[column % 4];
            end
        end
    end

    function automatic logic eligible(input row_phase_t phase);
        return phase == NEED_A || phase == NEED_UPDATE || phase == NEED_R;
    endfunction

    function automatic wide_t majority_carry(input wide_t a, input wide_t b, input wide_t c);
        return ((a & b) | (b & c) | (c & a)) << 1;
    endfunction

    always_comb begin
        dispatch_phase = state;
        // The dependent burst starts on the following clock. The result
        // driving the next burst is stored on this same dispatch edge.
        if (EARLY_ROW_SCHEDULING && sum_valid && delta_tag.op == DOT_A)
            dispatch_phase[delta_tag.slot] = NEED_UPDATE;
        if (EARLY_ROW_SCHEDULING && update_valid && update_tag.quarter == 3)
            dispatch_phase[update_tag.slot] = NEED_R;
        chosen = eligible(dispatch_phase[retire]) ? retire : !retire;
        choose_valid = eligible(dispatch_phase[chosen]);
        case (burst)
            DELTA_BURST: operation = DOT_A;
            PROJECTION_BURST: operation = DOT_R;
            default: begin
                case (term)
                    0: operation = DECAY;
                    1: operation = VALUE;
                    default: operation = TRANSITION;
                endcase
            end
        endcase
        case (operation)
            DOT_A: coeff_plane = 3;
            DOT_R: coeff_plane = 0;
            DECAY: coeff_plane = 1;
            VALUE: coeff_plane = 2;
            default: coeff_plane = 4;
        endcase
    end

    for (genvar lane = 0; lane < 4; lane++) begin : lanes
        wire [3:0] column = {quarter, 2'(lane)};
        wide_t decay_word, value_word;
        always_ff @(posedge clk) begin
            if (dispatch) begin
                case (operation)
                    VALUE: left[lane] <= value[active_slot];
                    TRANSITION: left[lane] <= delta[active_slot];
                    default: left[lane] <= state_words[active_slot][column];
                endcase
                right[lane] <= COEFFICIENT_QUARTET ? coefficient_words[lane] : coefficient[coeff_plane][column];
            end
            if (prod_valid && prod_tag.op == DECAY) decay_word <= signed_terms[lane];
            if (prod_valid && prod_tag.op == VALUE) value_word <= signed_terms[lane];
            if (prod_valid && prod_tag.op == TRANSITION) begin
                update_sum[lane] <= decay_word ^ value_word ^ signed_terms[lane];
                update_carry[lane] <= majority_carry(decay_word, value_word, signed_terms[lane]);
            end
        end
        assign signed_terms[lane] = {{4{raw_product[lane][63]}}, raw_product[lane]};
        if (!PAIRED_FINISH) begin : per_lane
            wide_t resolved_update;
            w8_wkv_carry_add resolve_update (
                .clk, .left(update_sum[lane]), .right(update_carry[lane]), .result(resolved_update)
            );
            if (FAST_FINISH) begin : direct_round
                w8_wkv_v2_round1 round_update (.clk, .raw(resolved_update), .rounded(rounded_update[lane]));
            end else begin : safe_round
                w8_wkv_round_q16_pipe round_update (.clk, .raw(resolved_update), .rounded(rounded_update[lane]));
            end
        end
    end

    // A projection request blocks new WKV rows, then waits for both row
    // contexts to retire. Its producer holds matrix_active through the last
    // return and must keep a blocked operands packet stable until accepted.
    wire select_matrix = SHARE_MATRIX_PRODUCTS && matrix_active && rows_empty;
    assign launch_ready = product_ready && !select_matrix;
    assign matrix_ready = product_ready && select_matrix;
    assign product_left = select_matrix ? matrix_activation : left;
    for (genvar lane = 0; lane < 4; lane++) begin : matrix_product_lane
        assign product_right[lane] = select_matrix
            ? {{24{matrix_weight[lane][7]}}, matrix_weight[lane]} : right[lane];
        // Signed 32 x signed 8 needs at most 40 bits, including full-width escapes.
        assign matrix_products[lane] = SHARE_MATRIX_PRODUCTS ? raw_product[lane][39:0] : '0;
    end
    assign prod_valid = product_valid && product_tag.op != MATRIX;
    assign prod_tag = product_tag;
    assign fallback_product_group = product_escape && prod_valid;
    assign matrix_products_valid = SHARE_MATRIX_PRODUCTS && product_valid && product_tag.op == MATRIX;
    assign matrix_products_last = SHARE_MATRIX_PRODUCTS && product_tag.slot;

    w8_wkv_v2_products #(.TAG_BITS($bits(tag_t)), .EXTERNAL_ESCAPE(EXTERNAL_ESCAPE), .HOLD_ESCAPE_INPUT(HOLD_ESCAPE_INPUT),
                        .FAST_OPERAND_BITS(FAST_OPERAND_BITS), .GROUPED_FINAL_ADD(GROUPED_FINAL_ADD)) p4 (
        .clk, .reset, .in_valid(select_matrix ? matrix_valid : launch_valid), .in_ready(product_ready),
        .in_tag(select_matrix ? {MATRIX, 2'b0, matrix_last} : launch_tag),
        .left(product_left), .right(product_right), .out_valid(product_valid), .used_escape(product_escape),
        .out_tag(product_tag), .products(raw_product),
        .wide_request, .wide_request_ready, .wide_left, .wide_right, .wide_response_valid,
        .wide_response_ready, .wide_response
    );

    if (FAST_FINISH) begin : short_dot_group
        wire [67:0] stage_sum = signed_terms[0] ^ signed_terms[1] ^ signed_terms[2];
        wire [67:0] stage_carry = majority_carry(signed_terms[0], signed_terms[1], signed_terms[2]);
        always_ff @(posedge clk) begin
            group_sum <= stage_sum ^ stage_carry ^ signed_terms[3];
            group_carry <= majority_carry(stage_sum, stage_carry, signed_terms[3]);
        end
        always_ff @(posedge clk) begin
            if (reset) dot_valid <= 0;
            else dot_valid <= prod_valid && (prod_tag.op == DOT_A || prod_tag.op == DOT_R);
            dot_tag <= prod_tag;
        end
    end else begin : long_dot_group
        w8_wkv_csa_reduce #(.TERMS(4), .STAGES(2)) fold_products (
            .clk, .terms(signed_terms), .sum(group_sum), .carry(group_carry)
        );
        w8_wkv_v2_tag #(.DEPTH(2), .WIDTH($bits(tag_t))) dot_group_tag (
        .clk, .reset, .in_valid(prod_valid && (prod_tag.op == DOT_A || prod_tag.op == DOT_R)),
        .in_tag(prod_tag), .out_valid(dot_valid), .out_tag(dot_tag)
        );
    end

    wire [67:0] join_sum = dot_sum ^ dot_carry ^ group_sum;
    wire [67:0] join_carry = majority_carry(dot_sum, dot_carry, group_sum);
    wire [67:0] combined_sum = join_sum ^ join_carry ^ group_carry;
    wire [67:0] combined_carry = majority_carry(join_sum, join_carry, group_carry);

    always_ff @(posedge clk) begin
        if (reset) begin
            dot_sum <= '0;
            dot_carry <= '0;
        end else if (dot_valid) begin
            if (dot_tag.quarter == 3) begin
                result_sum <= combined_sum;
                result_carry <= combined_carry;
                dot_sum <= '0;
                dot_carry <= '0;
            end else begin
                dot_sum <= combined_sum;
                dot_carry <= combined_carry;
            end
        end
    end

    logic sum_valid;
    if (PAIRED_FINISH) begin : paired
        logic quartet_arrived, dot_arrived;
        tag_t quartet_tag, arrived_dot_tag;
        always_ff @(posedge clk) begin
            if (reset) begin
                quartet_arrived <= 0;
                dot_arrived <= 0;
            end else begin
                quartet_arrived <= prod_valid && prod_tag.op == TRANSITION;
                dot_arrived <= dot_valid && dot_tag.quarter == 3;
            end
            quartet_tag <= prod_tag;
            arrived_dot_tag <= dot_tag;
        end
        w8_wkv_v2_finish_pair #(.TAG_BITS($bits(tag_t)), .FAST_FINISH(FAST_FINISH)) finish_pairs (
            .clk, .reset, .quartet_valid(quartet_arrived), .quartet_in_tag(quartet_tag),
            .quartet_sum(update_sum), .quartet_carry(update_carry),
            .dot_valid(dot_arrived), .dot_in_tag(arrived_dot_tag), .dot_sum(result_sum), .dot_carry(result_carry),
            .updated_valid(update_valid), .updated_tag(update_tag), .updated(rounded_update),
            .rounded_dot_valid(sum_valid), .rounded_dot_tag(delta_tag), .rounded_dot
        );
    end else begin : independent
        w8_wkv_carry_add resolve_dot (.clk, .left(result_sum), .right(result_carry), .result(resolved_dot));
        if (FAST_FINISH) begin : direct_dot
            w8_wkv_v2_round1 round_dot (.clk, .raw(resolved_dot), .rounded(rounded_dot));
        end else begin : safe_dot
            w8_wkv_round_q16_pipe round_dot (.clk, .raw(resolved_dot), .rounded(rounded_dot));
        end
        w8_wkv_v2_tag #(.DEPTH(FAST_FINISH ? 4 : 6), .WIDTH($bits(tag_t))) final_dot_tag (
            .clk, .reset, .in_valid(dot_valid && dot_tag.quarter == 3), .in_tag(dot_tag),
            .out_valid(sum_valid), .out_tag(delta_tag)
        );
        w8_wkv_v2_tag #(.DEPTH(FAST_FINISH ? 4 : 6), .WIDTH($bits(tag_t))) state_update_tag (
            .clk, .reset, .in_valid(prod_valid && prod_tag.op == TRANSITION), .in_tag(prod_tag),
            .out_valid(update_valid), .out_tag(update_tag)
        );
    end

    // Wide payload registers are written under local acceptance and result
    // enables. Reset affects ownership and validity without clearing payloads.
    always_ff @(posedge clk) begin
        if (row_valid && row_ready) value[allocate] <= row_value;
        if (sum_valid && delta_tag.op == DOT_A) delta[delta_tag.slot] <= rounded_dot;
        if (sum_valid && delta_tag.op == DOT_R) projected[delta_tag.slot] <= rounded_dot;
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            state[0] <= EMPTY;
            state[1] <= EMPTY;
            allocate <= 0;
            retire <= 0;
            active <= 0;
            launch_valid <= 0;
        end else begin
            if (retire_row) begin
                state[retire] <= EMPTY;
                retire <= !retire;
            end
            if (row_valid && row_ready) begin
                state[allocate] <= NEED_A;
                allocate <= !allocate;
            end
            if (sum_valid) state[delta_tag.slot] <= delta_tag.op == DOT_A ? NEED_UPDATE : DONE;
            if (update_valid && update_tag.quarter == 3) state[update_tag.slot] <= NEED_R;
            if (choose_next) begin
                active <= 1;
                active_slot <= chosen;
                quarter <= 0;
                term <= 0;
                case (dispatch_phase[chosen])
                    NEED_A: begin burst <= DELTA_BURST; state[chosen] <= RUN_A; end
                    NEED_UPDATE: begin burst <= UPDATE_BURST; state[chosen] <= RUN_UPDATE; end
                    default: begin burst <= PROJECTION_BURST; state[chosen] <= RUN_R; end
                endcase
            end else if (dispatch) begin
                if (dispatch_last) begin
                    active <= 0;
                    term <= 0;
                    quarter <= 0;
                end else if (burst != UPDATE_BURST || term == 2) begin
                    term <= 0;
                    quarter <= quarter + 1'b1;
                end else term <= term + 1'b1;
            end
            if (!launch_valid || launch_ready) launch_valid <= dispatch;
            // The last dispatch retains the previous burst's tag on a handoff.
            if (dispatch) launch_tag <= {operation, quarter, active_slot};
        end
    end
endmodule

module w8_wkv_v2_round1 (
    input logic clk,
    input logic signed [67:0] raw,
    output logic signed [31:0] rounded
);
    wire [31:0] quotient = raw[47:16];
    wire increment = raw[15] && ((|raw[14:0]) || raw[16]);
    wire high = !raw[67] && ((|raw[66:47]) || (increment && quotient == 32'h7fff_ffff));
    wire low = raw[67] && !(&raw[66:47]);
    wire [31:0] bumped = quotient + {31'b0, increment};

    always_ff @(posedge clk) begin
        if (low) rounded <= 32'sh8000_0000;
        else if (high) rounded <= 32'sh7fff_ffff;
        else rounded <= bumped;
    end
endmodule
