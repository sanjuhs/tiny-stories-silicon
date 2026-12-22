module token_text #(
    parameter integer ROM_AW = 21
) (
    input  logic clk,
    input  logic reset,
    input  logic [ROM_AW-1:0] lengths_base,
    input  logic [ROM_AW-1:0] offsets_base,
    input  logic [ROM_AW-1:0] bytes_base,
    input  logic [11:0] token_id,
    input  logic token_valid,
    output logic token_ready,
    output logic token_done,
    output logic rom_req_valid,
    input  logic rom_req_ready,
    output logic [ROM_AW-1:0] rom_addr,
    input  logic rom_data_valid,
    output logic rom_data_ready,
    input  logic [7:0] rom_data,
    output logic text_valid,
    input  logic text_ready,
    output logic [7:0] text_byte,
    output logic text_last
);
    typedef enum logic [2:0] {
        IDLE, REQUEST_LOW, REQUEST_HIGH, REQUEST_LENGTH, REQUEST_TEXT, SEND_TEXT
    } state_t;

    state_t state;
    logic awaiting_data;
    logic [11:0] token;
    logic [15:0] offset;
    logic [2:0] pair_index;
    logic [3:0] bytes_remaining;
    logic [ROM_AW-1:0] text_addr;
    logic [3:0] length_high, length_low;

    assign token_ready = state == IDLE;
    assign rom_req_valid = state != IDLE && state != SEND_TEXT && !awaiting_data;
    assign rom_data_ready = awaiting_data;
    assign text_valid = state == SEND_TEXT;
    assign text_last = text_valid && bytes_remaining == 1;
    assign {length_high, length_low} = rom_data;

    always_comb begin
        case (state)
            REQUEST_LOW: rom_addr = offsets_base + {{(ROM_AW-9){1'b0}}, token[11:4], 1'b0};
            REQUEST_HIGH: rom_addr = offsets_base + {{(ROM_AW-9){1'b0}}, token[11:4], 1'b1};
            REQUEST_LENGTH: rom_addr = lengths_base + {{(ROM_AW-11){1'b0}}, token[11:4], pair_index};
            REQUEST_TEXT: rom_addr = text_addr;
            default: rom_addr = 0;
        endcase
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            state <= IDLE;
            awaiting_data <= 0;
            token <= 0;
            offset <= 0;
            pair_index <= 0;
            bytes_remaining <= 0;
            text_addr <= 0;
            text_byte <= 0;
            token_done <= 0;
        end else begin
            token_done <= 0;
            if (token_valid && token_ready) begin
                token <= token_id;
                offset <= 0;
                pair_index <= 0;
                if (token_id == 0)
                    token_done <= 1;
                else
                    state <= REQUEST_LOW;
            end

            if (rom_req_valid && rom_req_ready)
                awaiting_data <= 1;

            if (rom_data_valid && rom_data_ready) begin
                awaiting_data <= 0;
                case (state)
                    REQUEST_LOW: begin
                        offset[7:0] <= rom_data;
                        state <= REQUEST_HIGH;
                    end
                    REQUEST_HIGH: begin
                        offset[15:8] <= rom_data;
                        state <= REQUEST_LENGTH;
                    end
                    REQUEST_LENGTH: begin
                        if (pair_index == token[3:1]) begin
                            bytes_remaining <= token[0] ? length_low : length_high;
                            text_addr <= bytes_base + {{(ROM_AW-16){1'b0}}, offset} +
                                         (token[0] ? {{(ROM_AW-4){1'b0}}, length_high} : ROM_AW'(0));
                            if ((token[0] ? length_low : length_high) != 0)
                                state <= REQUEST_TEXT;
                            else begin
                                state <= IDLE;
                                token_done <= 1;
                            end
                        end else begin
                            offset <= offset + {12'b0, length_high} + {12'b0, length_low};
                            pair_index <= pair_index + 1'b1;
                        end
                    end
                    REQUEST_TEXT: begin
                        text_byte <= rom_data;
                        state <= SEND_TEXT;
                    end
                    default: state <= IDLE;
                endcase
            end

            if (text_valid && text_ready) begin
                bytes_remaining <= bytes_remaining - 1'b1;
                text_addr <= text_addr + 1'b1;
                if (text_last) begin
                    state <= IDLE;
                    token_done <= 1;
                end else
                    state <= REQUEST_TEXT;
            end
        end
    end
endmodule
