// One ROM byte client for the frozen raw99 virtual address space.
// The selected bank keeps its receive credit until the physical response.
module w14_raw99_rom_byte_reader #(
    parameter bit ROTATE_STRIPE = 1
) (
    input  logic clk, reset,
    input  logic req_valid,
    output logic req_ready,
    input  logic [20:0] req_address,
    output logic byte_valid,
    input  logic byte_ready,
    output logic [7:0] byte_data,
    output logic byte_error,
    output logic idle,
    output logic [98:0] rom_want, rom_credit,
    output logic [98:0][11:0] rom_address,
    input  logic [98:0] rom_start, rom_valid,
    input  logic [98:0][31:0] rom_word
);
    typedef enum logic [1:0] {IDLE, REQUEST, WAIT_WORD, SEND} phase_t;
    phase_t phase;
    logic address_valid;
    logic [6:0] mapped_bank, bank;
    logic [11:0] mapped_address, address;
    logic [1:0] byte_select;
    logic [18:0] requested_word;
    logic [1:0] cached_valid, hit;
    logic [1:0][18:0] cached_tag;
    logic [1:0][31:0] cached_word;
    logic victim;
    wire cache_hit = address_valid && (|hit);
    wire hit_slot = hit[1];

    w14_raw99_bulk_address #(.ROTATE_STRIPE(ROTATE_STRIPE)) mapper (
        .virtual_word(req_address[20:2]), .valid(address_valid), .bank(mapped_bank), .word_address(mapped_address)
    );

    assign idle = phase == IDLE;
    assign req_ready = !reset && idle;
    assign byte_valid = !reset && phase == SEND;
    for (genvar slot = 0; slot < 2; ++slot) begin : lookup
        assign hit[slot] = cached_valid[slot] && cached_tag[slot] == req_address[20:2];
    end
    for (genvar index = 0; index < 99; ++index) begin : physical_request
        assign rom_want[index] = !reset && phase == REQUEST && bank == 7'(index);
        assign rom_credit[index] = !reset && (phase == REQUEST || phase == WAIT_WORD) && bank == 7'(index);
        assign rom_address[index] = address;
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            bank <= 0;
            address <= 0;
            byte_select <= 0;
            byte_data <= 0;
            byte_error <= 0;
            cached_valid <= '0;
            victim <= 0;
        end else begin
            case (phase)
                IDLE: if (req_valid) begin
                    bank <= mapped_bank;
                    address <= mapped_address;
                    byte_select <= req_address[1:0];
                    requested_word <= req_address[20:2];
                    byte_data <= cache_hit ? cached_word[hit_slot][{req_address[1:0], 3'b0} +: 8] : 8'd0;
                    byte_error <= !address_valid;
                    if (cache_hit) victim <= !hit_slot;
                    phase <= address_valid && !cache_hit ? REQUEST : SEND;
                end
                REQUEST: if (rom_start[bank]) phase <= WAIT_WORD;
                WAIT_WORD: if (rom_valid[bank]) begin
                    byte_data <= rom_word[bank][{byte_select, 3'b0} +: 8];
                    // Gamma and beta scans alternate two immutable words.
                    cached_tag[victim] <= requested_word;
                    cached_word[victim] <= rom_word[bank];
                    cached_valid[victim] <= 1;
                    victim <= !victim;
                    phase <= SEND;
                end
                SEND: if (byte_ready) phase <= IDLE;
                default: phase <= IDLE;
            endcase
        end
    end
endmodule
