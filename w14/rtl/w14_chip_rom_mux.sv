// Share byte ROM transactions and direct embedding reads on the raw99 fabric.
module w14_chip_rom_mux #(
    parameter int BYTE_CLIENTS = 4,
    localparam int CLIENT_BITS = BYTE_CLIENTS > 1 ? $clog2(BYTE_CLIENTS) : 1
) (
    input  logic clk, reset,
    input  logic [BYTE_CLIENTS-1:0] request_valid,
    output logic [BYTE_CLIENTS-1:0] request_ready,
    input  logic [BYTE_CLIENTS-1:0][20:0] request_address,
    output logic [BYTE_CLIENTS-1:0] byte_valid,
    input  logic [BYTE_CLIENTS-1:0] byte_ready,
    output logic [7:0] byte_data,
    output logic byte_error,
    input  logic [98:0] embedding_want, embedding_credit,
    input  logic [98:0][11:0] embedding_address,
    output logic [98:0] embedding_start, embedding_valid,
    output logic aux_claim, aux_idle,
    output logic [98:0] aux_want, aux_credit,
    output logic [98:0][11:0] aux_address,
    input  logic [98:0] aux_start, aux_valid,
    input  logic [98:0][31:0] aux_word
);
    typedef enum logic [1:0] {IDLE, EMBEDDING, READ_BYTE} owner_t;
    owner_t owner;
    logic [CLIENT_BITS-1:0] selected, receiver;
    logic found, reader_ready, reader_valid, reader_idle;
    logic [98:0] reader_want, reader_credit;
    logic [98:0][11:0] reader_address;
    wire requested_embedding = |embedding_credit;
    wire accept_byte = !reset && owner == IDLE && found && reader_ready;
    wire taking_byte = owner == READ_BYTE && reader_valid && byte_ready[receiver];

    always_comb begin
        selected = '0;
        found = 0;
        for (int client = 0; client < BYTE_CLIENTS; client++) begin
            if (!found && request_valid[client]) begin
                selected = CLIENT_BITS'(client);
                found = 1;
            end
        end
    end
    for (genvar client = 0; client < BYTE_CLIENTS; client++) begin : byte_handshake
        assign request_ready[client] = accept_byte && selected == CLIENT_BITS'(client);
        assign byte_valid[client] = !reset && owner == READ_BYTE && receiver == CLIENT_BITS'(client) && reader_valid;
    end

    assign aux_claim = !reset && (owner != IDLE || found || requested_embedding);
    assign aux_idle = !found && !requested_embedding && reader_idle;
    assign aux_want = owner == EMBEDDING ? embedding_want : reader_want;
    assign aux_credit = owner == EMBEDDING ? embedding_credit : reader_credit;
    assign aux_address = owner == EMBEDDING ? embedding_address : reader_address;
    assign embedding_start = owner == EMBEDDING ? aux_start : '0;
    assign embedding_valid = owner == EMBEDDING ? aux_valid : '0;

    w14_raw99_rom_byte_reader reader (
        .clk, .reset, .req_valid(!reset && owner == IDLE && found), .req_ready(reader_ready),
        .req_address(request_address[selected]), .byte_valid(reader_valid),
        .byte_ready(owner == READ_BYTE && byte_ready[receiver]), .byte_data, .byte_error, .idle(reader_idle),
        .rom_want(reader_want), .rom_credit(reader_credit), .rom_address(reader_address),
        .rom_start(owner == READ_BYTE ? aux_start : '0),
        .rom_valid(owner == READ_BYTE ? aux_valid : '0), .rom_word(aux_word)
    );

    always_ff @(posedge clk) begin
        if (reset) begin
            owner <= IDLE;
            receiver <= 0;
        end else begin
            case (owner)
                IDLE: if (accept_byte) begin
                    receiver <= selected;
                    owner <= READ_BYTE;
                end else if (requested_embedding) owner <= EMBEDDING;
                EMBEDDING: if (!requested_embedding) owner <= IDLE;
                READ_BYTE: if (taking_byte) owner <= IDLE;
                default: owner <= IDLE;
            endcase
        end
    end
endmodule
