// Rolling 68-byte packets for the native 8- or 16-stripe INT4 vocabulary.
// Consecutive rows occupy slots indexed by their low row bits. The scales use the
// first six banks in the all-four pack or the first eight in the mixed pack.
module w8_x32_vocab_prefetch #(
    parameter logic [11:0] WEIGHT_BANK_BASE = 12'd384,
    parameter bit EXTERNAL_FABRIC = 0,
    parameter int ROW_STRIPES = 16,
    parameter int SCALE_BANKS = 6,
    parameter int ROW_SLOTS = 4
) (
    input  logic clk, reset,
    input  logic [3:0] address_cycles, release_cycles, read_cycles,
    input  logic rom_allow_start,
    input  logic scan_valid,
    output logic scan_ready,
    input  logic [11:0] scan_index,
    input  logic cmd_valid,
    output logic cmd_ready,
    output logic cmd_error,
    input  logic [11:0] cmd_index,
    input  logic [2:0] cmd_scale_bank,
    input  logic [11:0] cmd_scale_address,
    output logic row_valid,
    input  logic row_ready,
    output logic [11:0] row_index,
    output logic [511:0] row_weights,
    output logic [31:0] row_scale_fp32,
    input  logic [63:0][31:0] bank_dout,
    output logic [63:0][11:0] bank_address,
    output logic [63:0] bank_start, bank_busy, bank_eval, bank_read,
    output logic [63:0] fabric_want,
    output logic [63:0][11:0] fabric_address,
    input  logic [63:0] fabric_start, fabric_resp_valid,
    output logic [63:0] fabric_resp_ready,
    input  logic [63:0][31:0] fabric_resp_word
);
    localparam int STRIPE_BITS = $clog2(ROW_STRIPES);
    localparam int BANKS_PER_ROW = 64 / ROW_STRIPES;
    localparam int WORDS_PER_BANK = 16 / BANKS_PER_ROW;
    localparam int WORD_INDEX_BITS = $clog2(WORDS_PER_BANK);
    localparam int COUNT_BITS = WORD_INDEX_BITS + 1;
    localparam int SLOT_BITS = $clog2(ROW_SLOTS);
    localparam int GROUPS_PER_SLOT = ROW_STRIPES / ROW_SLOTS;
    localparam int SLOT_GROUP_BITS = GROUPS_PER_SLOT > 1 ? $clog2(GROUPS_PER_SLOT) : 1;
    localparam int BASE_BITS = 12 - WORD_INDEX_BITS;

    logic [11:0] next_command, next_row;
    logic [ROW_SLOTS-1:0] occupied, scale_sent, scale_arrived, complete;
    logic [ROW_SLOTS-1:0][SLOT_GROUP_BITS-1:0] row_group;
    logic [ROW_SLOTS-1:0][BASE_BITS-1:0] row_word_base;
    logic [ROW_SLOTS-1:0][2:0] scale_bank;
    logic [ROW_SLOTS-1:0][11:0] scale_address;
    logic [ROW_SLOTS-1:0][BANKS_PER_ROW-1:0][COUNT_BITS-1:0] sent, received;
    logic [ROW_SLOTS-1:0][511:0] packet_weights;
    logic [ROW_SLOTS-1:0][31:0] packet_scale;
    logic [63:0] bank_wanted, resp_valid, request_scale, response_scale;
    logic [SCALE_BANKS-1:0] scale_response_tag;
    logic [63:0][11:0] req_address;
    logic [63:0][31:0] response_word;
    logic [SCALE_BANKS-1:0][SLOT_BITS-1:0] selected_scale_slot, response_scale_slot;

    wire dequeue = row_valid && row_ready;
    wire scan_accepted = scan_valid && scan_ready;
    wire command_accepted = cmd_valid && cmd_ready;
    wire command_in_range = cmd_index == next_command && {1'b0, cmd_scale_bank} < 4'(SCALE_BANKS);
    wire enqueue = command_accepted && command_in_range;
    wire [SLOT_BITS-1:0] head = next_row[SLOT_BITS-1:0];
    wire [SLOT_BITS-1:0] tail = next_command[SLOT_BITS-1:0];

    // Each stripe covers whole aligned in-bank rows, 1024 local addresses total.
    if (ROW_STRIPES != 8 && ROW_STRIPES != 16) begin : invalid_row_stripes
        initial $fatal(1, "Vocabulary loader supports eight or sixteen row stripes");
    end
    if (SCALE_BANKS != 6 && SCALE_BANKS != 8) begin : invalid_scale_banks
        initial $fatal(1, "Vocabulary loader supports six or eight scale banks");
    end
    if (ROW_SLOTS != 2 && ROW_SLOTS != 4 && ROW_SLOTS != 8) begin : invalid_row_slots
        initial $fatal(1, "Vocabulary loader supports two, four or eight row slots");
    end
    if (WEIGHT_BANK_BASE[WORD_INDEX_BITS-1:0] != 0 || WEIGHT_BANK_BASE > 12'd3072) begin : invalid_bank_base
        initial $fatal(1, "Vocabulary bank base must leave 1024 aligned local addresses");
    end

    assign scan_ready = !reset && occupied == 0;
    assign cmd_ready = !reset && !scan_accepted && !occupied[tail];
    assign row_valid = !reset && complete[head];
    assign row_index = next_row;
    assign row_weights = packet_weights[head];
    assign row_scale_fp32 = packet_scale[head];
    assign response_scale = {{(64-SCALE_BANKS){1'b0}}, scale_response_tag};

    always_ff @(posedge clk) begin
        if (reset) begin
            next_command <= '0;
            next_row <= '0;
            cmd_error <= 0;
        end else if (scan_accepted) begin
            next_command <= scan_index;
            next_row <= scan_index;
            cmd_error <= 0;
        end else begin
            if (enqueue) next_command <= next_command + 1'b1;
            if (command_accepted && !command_in_range) cmd_error <= 1;
            if (dequeue) next_row <= next_row + 1'b1;
        end
    end

    if (EXTERNAL_FABRIC) begin : external_fabric
        // The owner controls phase enables and routes only this client's starts
        // and responses here. It retains ownership while any reads are in flight.
        assign fabric_want = reset ? '0 : bank_wanted;
        assign fabric_address = req_address;
        assign fabric_resp_ready = {64{!reset}};
        assign bank_start = fabric_start;
        assign resp_valid = fabric_resp_valid;
        assign response_word = fabric_resp_word;
        assign bank_address = '0;
        assign bank_busy = '0;
        assign bank_eval = '0;
        assign bank_read = '0;
    end else begin : internal_fabric
        assign fabric_want = '0;
        assign fabric_address = '0;
        assign fabric_resp_ready = '0;
        w8_x32_rom64_fabric fabric (
            .clk, .reset, .allow_start(rom_allow_start), .address_cycles, .release_cycles, .read_cycles,
            .want(bank_wanted), .request_address(req_address), .response_valid(resp_valid),
            .response_ready(64'hffffffffffffffff), .response_word, .bank_dout,
            .bank_address, .bank_start, .bank_busy, .bank_eval, .bank_read
        );
    end

    for (genvar bank = 0; bank < 64; ++bank) begin : banks
        localparam int SLOT = (bank / BANKS_PER_ROW) % ROW_SLOTS;
        localparam int LANE = bank % BANKS_PER_ROW;
        localparam int GROUP = bank / (ROW_SLOTS * BANKS_PER_ROW);
        wire weight_waiting = occupied[SLOT] && row_group[SLOT] == SLOT_GROUP_BITS'(GROUP) &&
                              sent[SLOT][LANE] < COUNT_BITS'(WORDS_PER_BANK);
        wire [11:0] weight_address = {row_word_base[SLOT], sent[SLOT][LANE][WORD_INDEX_BITS-1:0]};
        if (bank < SCALE_BANKS) begin : with_scale
            logic found, want, scale;
            logic [SLOT_BITS-1:0] candidate, slot;
            // Honor FIFO age across the scale and weight requests for this
            // physical bank. A row's scale precedes its own first weight.
            always_comb begin
                found = 0;
                want = 0;
                scale = 0;
                slot = 0;
                for (int age = 0; age < ROW_SLOTS; ++age) begin
                    candidate = head + SLOT_BITS'(age);
                    if (!found && occupied[candidate]) begin
                        if (!scale_sent[candidate] && scale_bank[candidate] == 3'(bank)) begin
                            found = 1;
                            want = 1;
                            scale = 1;
                            slot = candidate;
                        end else if (candidate == SLOT_BITS'(SLOT) && weight_waiting) begin
                            found = 1;
                            want = 1;
                        end
                    end
                end
            end
            assign bank_wanted[bank] = want;
            assign request_scale[bank] = scale;
            assign selected_scale_slot[bank] = slot;
            assign req_address[bank] = scale ? scale_address[slot] : weight_address;
            always_ff @(posedge clk) begin
                if (bank_start[bank]) begin
                    scale_response_tag[bank] <= scale;
                    response_scale_slot[bank] <= slot;
                end
            end
        end else begin : weight_only
            assign bank_wanted[bank] = weight_waiting;
            assign request_scale[bank] = 0;
            assign req_address[bank] = weight_address;
        end
    end

    for (genvar slot = 0; slot < ROW_SLOTS; ++slot) begin : slots
        wire load_slot = enqueue && tail == SLOT_BITS'(slot);
        wire remove_slot = dequeue && head == SLOT_BITS'(slot);
        wire [2:0] selected_scale = scale_bank[slot];
        wire [5:0] scale_bank_id = {3'b0, selected_scale};
        wire launch_scale = occupied[slot] && bank_start[scale_bank_id] && request_scale[scale_bank_id] &&
                            selected_scale_slot[selected_scale] == SLOT_BITS'(slot);
        wire retire_scale = occupied[slot] && resp_valid[scale_bank_id] && response_scale[scale_bank_id] &&
                            response_scale_slot[selected_scale] == SLOT_BITS'(slot);
        wire [BANKS_PER_ROW-1:0] lane_done;
        assign complete[slot] = occupied[slot] && (&lane_done) && scale_arrived[slot];

        always_ff @(posedge clk) begin
            if (reset) begin
                occupied[slot] <= 0;
                row_group[slot] <= '0;
                scale_bank[slot] <= '0;
                scale_sent[slot] <= 0;
                scale_arrived[slot] <= 0;
            end else if (load_slot) begin
                occupied[slot] <= 1;
                row_group[slot] <= GROUPS_PER_SLOT == 1 ? '0 : SLOT_GROUP_BITS'(cmd_index >> SLOT_BITS);
                row_word_base[slot] <= WEIGHT_BANK_BASE[11:WORD_INDEX_BITS] +
                                       BASE_BITS'(cmd_index[11:STRIPE_BITS]);
                scale_bank[slot] <= cmd_scale_bank;
                scale_address[slot] <= cmd_scale_address;
                scale_sent[slot] <= 0;
                scale_arrived[slot] <= 0;
            end else begin
                if (remove_slot) occupied[slot] <= 0;
                if (launch_scale) scale_sent[slot] <= 1;
                if (retire_scale) begin
                    scale_arrived[slot] <= 1;
                    packet_scale[slot] <= response_word[scale_bank_id];
                end
            end
        end

        for (genvar lane = 0; lane < BANKS_PER_ROW; ++lane) begin : weight_lane
            logic [GROUPS_PER_SLOT-1:0] launches, returns;
            logic [GROUPS_PER_SLOT-1:0][31:0] returning_words;
            logic [31:0] data;
            wire [WORD_INDEX_BITS-1:0] receive_index = received[slot][lane][WORD_INDEX_BITS-1:0];
            assign lane_done[lane] = received[slot][lane] == COUNT_BITS'(WORDS_PER_BANK);
            for (genvar group = 0; group < GROUPS_PER_SLOT; ++group) begin : weight_source
                localparam int BANK = BANKS_PER_ROW * (ROW_SLOTS * group + slot) + lane;
                wire selected = occupied[slot] && row_group[slot] == SLOT_GROUP_BITS'(group);
                assign launches[group] = selected && bank_start[BANK] && !request_scale[BANK];
                assign returns[group] = selected && resp_valid[BANK] && !response_scale[BANK];
                assign returning_words[group] = response_word[BANK] & {32{returns[group]}};
            end
            always_comb begin
                data = '0;
                for (int group = 0; group < GROUPS_PER_SLOT; ++group)
                    data |= returning_words[group];
            end
            always_ff @(posedge clk) begin
                if (reset || load_slot) begin
                    sent[slot][lane] <= '0;
                    received[slot][lane] <= '0;
                end else begin
                    if (|launches) sent[slot][lane] <= sent[slot][lane] + 1'b1;
                    if (|returns) received[slot][lane] <= received[slot][lane] + 1'b1;
                end
            end
            for (genvar word_index = 0; word_index < WORDS_PER_BANK; ++word_index) begin : bank_word
                always_ff @(posedge clk) begin
                    if ((|returns) && receive_index == WORD_INDEX_BITS'(word_index))
                        packet_weights[slot][32 * (BANKS_PER_ROW * word_index + lane) +: 32] <= data;
                end
            end
        end
    end
endmodule
