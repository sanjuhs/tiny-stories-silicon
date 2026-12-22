// Read a packed little-endian 32-bit table entry over the shared byte ROM port.
module w8_rom_word_reader #(
    parameter integer ADDR_BITS = 18,
    parameter integer INDEX_BITS = 10
) (
    input  logic clk,
    input  logic reset,
    input  logic req_valid,
    output logic req_ready,
    input  logic [ADDR_BITS-1:0] table_base,
    input  logic [INDEX_BITS-1:0] word_index,
    output logic word_valid,
    input  logic word_ready,
    output logic [31:0] word_data,
    output logic word_error,
    output logic rom_req_valid,
    input  logic rom_req_ready,
    output logic [ADDR_BITS-1:0] rom_address,
    input  logic rom_byte_valid,
    output logic rom_byte_ready,
    input  logic [7:0] rom_byte,
    input  logic rom_byte_error
);
    typedef enum logic [1:0] {IDLE, REQUEST, WAIT_BYTE, SEND} phase_t;
    phase_t phase;
    logic [1:0] byte_number;
    wire [ADDR_BITS:0] word_address = {1'b0, table_base} + { {(ADDR_BITS-INDEX_BITS-1){1'b0}}, word_index, 2'b00 };

    assign req_ready = !reset && phase == IDLE;
    assign rom_req_valid = !reset && phase == REQUEST;
    assign rom_byte_ready = !reset && phase == WAIT_BYTE;
    assign word_valid = !reset && phase == SEND;

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            byte_number <= 0;
            rom_address <= 0;
            word_data <= 0;
            word_error <= 0;
        end else begin
            case (phase)
                IDLE: if (req_valid) begin
                    byte_number <= 0;
                    word_data <= 0;
                    rom_address <= word_address[ADDR_BITS-1:0];
                    word_error <= word_address[ADDR_BITS] || table_base[1:0] != 0;
                    phase <= (word_address[ADDR_BITS] || table_base[1:0] != 0) ? SEND : REQUEST;
                end
                REQUEST: if (rom_req_ready)
                    phase <= WAIT_BYTE;
                WAIT_BYTE: if (rom_byte_valid) begin
                    if (rom_byte_error) begin
                        word_error <= 1;
                        word_data <= 0;
                        phase <= SEND;
                    end else begin
                        word_data[8*byte_number +: 8] <= rom_byte;
                        if (byte_number == 3) begin
                            phase <= SEND;
                        end else begin
                            byte_number <= byte_number + 1'b1;
                            rom_address <= rom_address + 1'b1;
                            phase <= REQUEST;
                        end
                    end
                end
                SEND: if (word_ready)
                    phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
