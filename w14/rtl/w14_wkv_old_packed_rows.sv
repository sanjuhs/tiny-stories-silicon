// Read an exact Q5/Q6 head into its compact code/scale form and decode row-wise.
// Four decode stages sustain one value per clock without writes to old Q16 scratch.
module w14_wkv_old_packed_rows (
    input  logic clk,
    input  logic reset,
    input  logic start_valid,
    output logic start_ready,
    input  logic q5_state,
    input  logic [12:0] state_base,
    input  logic next_row_allowed,
    output logic row_valid,
    input  logic row_ready,
    output logic [3:0] row_index,
    output logic [15:0][31:0] row_values,
    output logic init_active,
    output logic done_valid,
    input  logic done_ready,
    output logic done_error,
    output logic saturated,
    output logic mem_req_valid,
    input  logic mem_req_ready,
    output logic [12:0] mem_addr,
    input  logic mem_resp_valid,
    output logic mem_resp_ready,
    input  logic mem_resp_error,
    input  logic [31:0] mem_read_data
);
    typedef enum logic [2:0] {IDLE, LOAD, BEGIN_ROW, DECODE, SEND, DONE} phase_t;
    phase_t phase;
    logic q5, pending, format_error;
    logic [12:0] state_in;
    logic [5:0] offered, received;
    logic [15:0][15:0][5:0] codes_by_row;
    logic [15:0][15:0] scale;
    logic [15:0][5:0] selected_row, staged_row;
    logic [15:0] row_select;
    logic [31:0] previous_word;
    logic [7:0] q5_scale_addresses;
    logic [4:0] issued_columns;
    logic [2:0] decode_valid, sign_bits;
    logic [2:0][3:0] columns;
    logic [1:0][4:0] spacing;
    logic [5:0] code_magnitude;
    logic [10:0] mantissa;
    logic [16:0] mantissa_product;
    logic [45:0] scaled_product;

    wire [5:0] words = q5 ? 6'd48 : 6'd56;
    wire [13:0] state_end = {1'b0, state_base} + (q5_state ? 14'd48 : 14'd56);
    wire invalid_span = state_end > 14'd7168;
    wire packed_scale = q5 ? |q5_scale_addresses : received >= 48;
    wire bad_format = packed_scale && (invalid_fp16(mem_read_data[15:0]) || invalid_fp16(mem_read_data[31:16]));
    wire take_response = mem_resp_valid && mem_resp_ready;
    wire good_response = take_response && !mem_resp_error;
    wire issue_value = phase == DECODE && issued_columns < 16;
    wire [3:0] column = issued_columns[3:0];
    wire [5:0] code = staged_row[column];
    wire [15:0] binary16 = scale[column];
    wire [63:0] crossed_word = {mem_read_data, previous_word};
    wire [7:0] fraction = scaled_product[7:0];
    wire round_up = fraction > 8'd128 || (fraction == 8'd128 && scaled_product[8]);
    wire [38:0] rounded = {1'b0, scaled_product[45:8]} + {38'b0, round_up};
    wire [38:0] limit = sign_bits[2] ? 39'd2147483648 : 39'd2147483647;
    wire clip = rounded > limit;
    wire [31:0] value = clip ? limit[31:0] : sign_bits[2] ? ~rounded[31:0] + 1'b1 : rounded[31:0];

    function automatic logic invalid_fp16(input logic [15:0] bits);
        invalid_fp16 = bits[14:10] == 31 || (bits[15] && bits[14:0] != 0);
    endfunction

    assign start_ready = !reset && phase == IDLE;
    assign row_valid = !reset && phase == SEND;
    assign done_valid = !reset && phase == DONE;
    assign init_active = !reset && phase == LOAD;
    assign mem_req_valid = init_active && offered < words && (!pending || good_response);
    assign mem_resp_ready = init_active && pending;
    assign mem_addr = state_in + {7'b0, offered};

    always_comb begin
        selected_row = '0;
        for (int row = 0; row < 16; row++) begin
            if (row_select[row]) selected_row |= codes_by_row[row];
        end
    end

    for (genvar pair = 0; pair < 8; pair++) begin : old_pair
        localparam logic [5:0] Q5_BASE = 6'(pair * 6);
        assign q5_scale_addresses[pair] = received == Q5_BASE + 6'd5;
        for (genvar odd = 0; odd < 2; odd++) begin : col
            localparam int COL = 2 * pair + odd;
            localparam logic [5:0] Q6_BASE = 6'(COL * 3);
            localparam logic [5:0] Q6_SCALE = 6'(48 + pair);
            always_ff @(posedge clk) begin
                if (!reset && decode_valid[2] && columns[2] == 4'(COL)) row_values[COL] <= value;
                if (good_response && received == (q5 ? Q5_BASE + 6'd5 : Q6_SCALE))
                    scale[COL] <= mem_read_data[16*odd +: 16];
            end
            for (genvar row = 0; row < 16; row++) begin : normalized_code
                localparam int Q5_BIT = 5 * row + 80 * odd;
                localparam int Q6_BIT = 6 * row;
                localparam int Q5_OFFSET = Q5_BIT % 32;
                localparam int Q6_OFFSET = Q6_BIT % 32;
                localparam logic [5:0] Q5_LAST = Q5_BASE + 6'((Q5_BIT + 4) / 32);
                localparam logic [5:0] Q6_LAST = Q6_BASE + 6'((Q6_BIT + 5) / 32);
                wire [63:0] q5_data = Q5_OFFSET > 27 ? crossed_word : {32'b0, mem_read_data};
                wire [63:0] q6_data = Q6_OFFSET > 26 ? crossed_word : {32'b0, mem_read_data};
                wire [4:0] code5 = q5_data[Q5_OFFSET +: 5];
                wire [5:0] code6 = q6_data[Q6_OFFSET +: 6];
                always_ff @(posedge clk) begin
                    if (good_response && received == (q5 ? Q5_LAST : Q6_LAST))
                        codes_by_row[row][COL] <= q5 ? {code5[4], code5} : code6;
                end
            end
        end
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            pending <= 0;
            q5 <= 0;
            state_in <= 0;
            offered <= 0;
            received <= 0;
            row_index <= 0;
            issued_columns <= 0;
            done_error <= 0;
            saturated <= 0;
            decode_valid <= 0;
        end else begin
            decode_valid <= {decode_valid[1:0], issue_value};
            if (issue_value) begin
                code_magnitude <= code[5] ? ~code + 1'b1 : code;
                mantissa <= {|binary16[14:10], binary16[9:0]};
                spacing[0] <= binary16[14:10] == 0 ? 5'd0 : binary16[14:10] - 1'b1;
                sign_bits[0] <= code[5];
                columns[0] <= column;
            end
            if (decode_valid[0]) begin
                mantissa_product <= code_magnitude * mantissa;
                spacing[1] <= spacing[0];
                sign_bits[1] <= sign_bits[0];
                columns[1] <= columns[0];
            end
            if (decode_valid[1]) begin
                scaled_product <= {29'b0, mantissa_product} << spacing[1];
                sign_bits[2] <= sign_bits[1];
                columns[2] <= columns[1];
            end
            if (decode_valid[2]) saturated <= saturated || clip;

            case (phase)
                IDLE: if (start_valid) begin
                    phase <= invalid_span ? DONE : LOAD;
                    done_error <= invalid_span;
                    saturated <= 0;
                    q5 <= q5_state;
                    state_in <= state_base;
                    offered <= 0;
                    received <= 0;
                    format_error <= 0;
                    row_index <= 0;
                    row_select <= 16'h0001;
                end
                LOAD: begin
                    if (mem_req_valid && mem_req_ready) begin
                        offered <= offered + 1'b1;
                        pending <= 1;
                    end else if (take_response) pending <= 0;
                    if (take_response) begin
                        if (mem_resp_error) begin
                            done_error <= 1;
                            phase <= DONE;
                        end else begin
                            received <= received + 1'b1;
                            previous_word <= mem_read_data;
                            // Check data format independently of the request path.
                            // No decoded rows are exposed before all scales pass.
                            format_error <= format_error || bad_format;
                            if (received == words - 1'b1) begin
                                done_error <= format_error || bad_format;
                                phase <= (format_error || bad_format) ? DONE : BEGIN_ROW;
                            end
                        end
                    end
                end
                BEGIN_ROW: if (next_row_allowed) begin
                    issued_columns <= 0;
                    staged_row <= selected_row;
                    phase <= DECODE;
                end
                DECODE: begin
                    if (issue_value) issued_columns <= issued_columns + 1'b1;
                    if (decode_valid[2] && columns[2] == 15) phase <= SEND;
                end
                SEND: if (row_ready) begin
                    if (row_index == 15) phase <= DONE;
                    else begin
                        row_index <= row_index + 1'b1;
                        row_select <= {row_select[14:0], 1'b0};
                        phase <= BEGIN_ROW;
                    end
                end
                DONE: if (done_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
