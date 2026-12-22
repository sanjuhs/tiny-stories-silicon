// Raw99 row reader command: initialize, fetch, stream, eight virtual word
// cursors, eight lengths, and eight take bits. Response: exhausted, eight
// pending bits, eight captured bits, and eight captured words.
module w14_raw99_prefetch #(
    parameter bit ROTATE_STRIPE = 1,
    parameter bit GROUPED = 1
) (
    input  logic clk, reset,
    input  logic [218:0] command,
    output logic [272:0] response,
    output logic [98:0] rom_want, rom_credit,
    output logic [98:0][11:0] rom_address,
    input  logic [98:0] rom_start, rom_valid,
    input  logic [98:0][31:0] rom_word
);
    logic initialize, fetching, stream, exhausted;
    logic [7:0][18:0] cursor;
    logic [7:0][6:0] words;
    logic [7:0] take, pending, captured;
    logic [7:0][31:0] packet;

    assign {initialize, fetching, stream, cursor, words, take} = command;
    assign response = {exhausted, pending, captured, packet};

    w14_x32_read_ahead #(
        .RAW99_BULK(1'b1), .RAW99_GROUPED(GROUPED), .STREAM_DEPTH(4), .ROTATE_STRIPE(ROTATE_STRIPE)
    ) reader (
        .clk, .reset, .initialize, .fetching, .stream, .initial_cursor(cursor), .initial_words(words),
        .take, .pending, .captured, .packet, .exhausted, .rom_want, .rom_credit, .reserved(),
        .rom_address, .rom_start, .rom_valid, .rom_word
    );
endmodule
