// A bounded per-row queue hides some of the physical ROM round trip.
// The fabric must allow one launch per aligned group of eight banks per
// clock. The fixed phase profile then guarantees one return per group.
module w14_x32_read_ahead #(
    parameter int BANK_BITS = 5,
    parameter int STREAM_DEPTH = 2,
    parameter bit ROTATE_STRIPE = 0,
    parameter bit RAW99_BULK = 0,
    parameter bit RAW99_GROUPED = 0,
    localparam int BANKS = RAW99_BULK ? 99 : 1 << BANK_BITS,
    localparam int WORD_BITS = RAW99_BULK ? 19 : 12 + BANK_BITS
) (
    input logic clk, reset,
    input logic initialize, fetching, stream,
    input logic [7:0][WORD_BITS-1:0] initial_cursor,
    input logic [7:0][6:0] initial_words,
    input logic [7:0] take,
    output logic [7:0] pending, captured,
    output logic [7:0][31:0] packet,
    output logic exhausted,
    output logic [BANKS-1:0] rom_want, rom_credit, reserved,
    output logic [BANKS-1:0][11:0] rom_address,
    input logic [BANKS-1:0] rom_start, rom_valid,
    input logic [BANKS-1:0][31:0] rom_word
);
    localparam int GROUP_SIZE = BANKS < 8 ? BANKS : 8;
    localparam int GROUPS = (BANKS + GROUP_SIZE - 1) / GROUP_SIZE;
    localparam int PHYSICAL_BANK_BITS = $clog2(BANKS);
    localparam int COUNT_BITS = $clog2(STREAM_DEPTH + 1);
    logic [7:0][WORD_BITS-1:0] cursor;
    logic [7:0][PHYSICAL_BANK_BITS-1:0] physical_bank;
    logic [7:0][11:0] physical_address;
    logic [7:0] address_valid;
    logic [7:0][6:0] words_left;
    logic [7:0] eligible;
    logic [BANKS-1:0] selected_valid;
    logic [BANKS-1:0][2:0] selected_owner;
    logic [BANKS-1:0][2:0] owner;
    logic [GROUPS-1:0][31:0] group_word;

    if (STREAM_DEPTH < 2 || STREAM_DEPTH > 4)
        initial $fatal(1, "Recurrent row prefetch needs two to four word credits");
    if (!RAW99_BULK && ROTATE_STRIPE && BANK_BITS != 5)
        initial $fatal(1, "The programmed bank rotation requires a 32-bank stripe");
    if (RAW99_GROUPED && !RAW99_BULK)
        initial $fatal(1, "Shared group addresses require the raw99 layout");

    assign exhausted = !(|words_left);

    // Logical cursors still advance in packed byte order. The programmed
    // image rotates the bank only within each fixed physical word address.
    for (genvar lane = 0; lane < 8; ++lane) begin : stripe_map
        if (RAW99_BULK) begin : full_image
            w14_raw99_bulk_address #(.ROTATE_STRIPE(ROTATE_STRIPE)) map (
                .virtual_word(cursor[lane]), .valid(address_valid[lane]),
                .bank(physical_bank[lane]), .word_address(physical_address[lane])
            );
        end else begin : fixed_stripe
            assign address_valid[lane] = 1'b1;
            assign physical_bank[lane] = cursor[lane][BANK_BITS-1:0] +
                                         (ROTATE_STRIPE ? cursor[lane][BANK_BITS +: BANK_BITS] : '0);
            assign physical_address[lane] = cursor[lane][WORD_BITS-1:BANK_BITS];
        end
    end

    if (RAW99_GROUPED) begin : grouped_requests
        w14_raw99_group_request mux (
            .clk, .reset, .initialize, .eligible(eligible & address_valid),
            .lane_bank(physical_bank), .lane_address(physical_address), .reserved, .rom_start,
            .selected_valid, .selected_owner, .selected_address(rom_address)
        );
    end else begin : bank_requests
        for (genvar bank = 0; bank < BANKS; ++bank) begin : request_bank
            logic [7:0] want_lane, selected;
            for (genvar lane = 0; lane < 8; ++lane) begin : request_lane
                assign want_lane[lane] = eligible[lane] && address_valid[lane] &&
                                         physical_bank[lane] == PHYSICAL_BANK_BITS'(bank);
                if (lane == 0) assign selected[lane] = want_lane[lane];
                else assign selected[lane] = want_lane[lane] && !(|want_lane[lane-1:0]);
            end
            assign selected_valid[bank] = |selected;
            always_comb begin
                rom_address[bank] = '0;
                selected_owner[bank] = '0;
                for (int lane = 0; lane < 8; ++lane) begin
                    rom_address[bank] |= {12{selected[lane]}} & physical_address[lane];
                    selected_owner[bank] |= {3{selected[lane]}} & 3'(lane);
                end
            end
        end
    end

    for (genvar bank = 0; bank < BANKS; ++bank) begin : track_owner
        assign rom_want[bank] = !reset && !initialize && fetching && !reserved[bank] && selected_valid[bank];
        assign rom_credit[bank] = !reset && (reserved[bank] || rom_want[bank]);
        always_ff @(posedge clk) begin
            if (reset) reserved[bank] <= 0;
            else if (rom_start[bank]) begin
                owner[bank] <= selected_owner[bank];
                reserved[bank] <= 1;
            end else if (rom_valid[bank]) reserved[bank] <= 0;
        end
    end

    for (genvar group = 0; group < GROUPS; ++group) begin : capture_group
        localparam int FIRST = group * GROUP_SIZE;
        localparam int MEMBERS = FIRST + GROUP_SIZE > BANKS ? BANKS - FIRST : GROUP_SIZE;
        always_comb begin
            group_word[group] = '0;
            for (int member = 0; member < MEMBERS; ++member)
                group_word[group] |= {32{rom_valid[FIRST + member]}} & rom_word[FIRST + member];
        end
`ifndef SYNTHESIS
        always_ff @(posedge clk)
            if (!reset) assert ($onehot0(rom_valid[FIRST +: MEMBERS]));
`endif
    end

    for (genvar lane = 0; lane < 8; ++lane) begin : read_lane
        logic [BANKS-1:0] grants, returns;
        logic [COUNT_BITS-1:0] issued, buffered;
        logic [31:0] returned_word;
        wire [COUNT_BITS:0] occupied = {1'b0, issued} + {1'b0, buffered};
        wire grant = |grants;
        wire returned = |returns;
        wire consume = stream && captured[lane] && take[lane];
        assign pending[lane] = issued != 0;
        assign captured[lane] = buffered != 0;
        assign eligible[lane] = words_left[lane] != 0 &&
                                occupied < (stream ? (COUNT_BITS + 1)'(STREAM_DEPTH) : (COUNT_BITS + 1)'(1));
        for (genvar bank = 0; bank < BANKS; ++bank) begin : track_bank
            assign grants[bank] = rom_start[bank] && selected_valid[bank] && selected_owner[bank] == 3'(lane);
            assign returns[bank] = rom_valid[bank] && reserved[bank] && owner[bank] == 3'(lane);
        end
        always_comb begin
            returned_word = '0;
            for (int group = 0; group < GROUPS - 1; ++group)
                returned_word |= {32{|returns[group * GROUP_SIZE +: GROUP_SIZE]}} & group_word[group];
            returned_word |= {32{|returns[BANKS-1:(GROUPS-1)*GROUP_SIZE]}} & group_word[GROUPS-1];
        end
        always_ff @(posedge clk) begin
            if (reset) begin
                cursor[lane] <= '0;
                words_left[lane] <= '0;
                issued <= 0;
                buffered <= 0;
            end else if (initialize) begin
                cursor[lane] <= initial_cursor[lane];
                words_left[lane] <= initial_words[lane];
                issued <= 0;
                buffered <= 0;
            end else begin
                if (grant) begin
                    cursor[lane] <= cursor[lane] + 1'b1;
                    words_left[lane] <= words_left[lane] - 1'b1;
                end
                if (grant != returned) issued <= grant ? issued + 1'b1 : issued - 1'b1;
                if (returned != consume) buffered <= returned ? buffered + 1'b1 : buffered - 1'b1;
            end
        end
        if (STREAM_DEPTH == 2) begin : pair
            logic [31:0] later;
            always_ff @(posedge clk) if (!reset && !initialize) begin
                if (returned && (buffered == 0 || consume)) packet[lane] <= returned_word;
                else if (consume) packet[lane] <= later;
                if (returned && buffered != 0 && !consume) later <= returned_word;
            end
        end else begin : deeper
            logic [STREAM_DEPTH-1:0][31:0] words;
            wire [COUNT_BITS-1:0] retained = buffered - COUNT_BITS'(consume);
            assign packet[lane] = words[0];
            for (genvar slot = 0; slot < STREAM_DEPTH; ++slot) begin : queue_slot
                wire [31:0] following_word;
                if (slot == STREAM_DEPTH - 1) assign following_word = '0;
                else assign following_word = words[slot + 1];
                // Pop first, then append the capture after every retained word.
                always_ff @(posedge clk) if (!reset && !initialize) begin
                    if (returned && retained == COUNT_BITS'(slot)) words[slot] <= returned_word;
                    else if (consume) words[slot] <= following_word;
                end
            end
        end
`ifndef SYNTHESIS
        always_ff @(posedge clk) if (!reset) begin
            assert ($onehot0(grants) && $onehot0(returns))
                else $fatal(1, "Read-ahead launches or responses could reorder a row");
            assert (occupied <= (COUNT_BITS + 1)'(STREAM_DEPTH) && (!returned || issued != 0))
                else $fatal(1, "Read-ahead credit was not reserved");
            if (fetching && eligible[lane]) assert (address_valid[lane])
                else $fatal(1, "Invalid virtual bulk word offered by the row descriptor");
        end
`endif
    end
`ifndef SYNTHESIS
    always_ff @(posedge clk) if (!reset && initialize)
        assert (reserved == '0 && rom_start == '0)
            else $fatal(1, "Changed a row descriptor with ROM work in flight");
`endif
endmodule
