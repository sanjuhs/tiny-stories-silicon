// Select a lane per physical arbitration group, so the banks in a group
// share one address mux. A reserved bank cannot win again until capture.
module w14_raw99_group_request (
    input  logic clk, reset, initialize,
    input  logic [7:0] eligible,
    input  logic [7:0][6:0] lane_bank,
    input  logic [7:0][11:0] lane_address,
    input  logic [98:0] reserved, rom_start,
    output logic [98:0] selected_valid,
    output logic [98:0][2:0] selected_owner,
    output logic [98:0][11:0] selected_address
);
    logic [7:0][2:0] next_lane, selected_lane;
    logic [7:0] has_lane, accepted;
    logic [7:0][6:0] selected_bank;
    logic [7:0][11:0] group_address;
    logic [7:0] launchable;

    for (genvar lane = 0; lane < 8; ++lane) begin : available_lane
        assign launchable[lane] = eligible[lane] && !reserved[lane_bank[lane]];
    end

    for (genvar group = 0; group < 8; ++group) begin : select_lane
        logic [98:0] group_launch;
        logic [7:0] contenders, preferred, priority_set, winner;
        for (genvar bank = 0; bank < 99; ++bank) begin : accepted_bank
            assign group_launch[bank] = ((bank % 64) / 8) == group && rom_start[bank];
        end
        assign accepted[group] = |group_launch;
        assign has_lane[group] = |contenders;
        assign priority_set = (|preferred) ? preferred : contenders;
        for (genvar lane = 0; lane < 8; ++lane) begin : lane_priority
            assign contenders[lane] = launchable[lane] && lane_bank[lane][5:3] == 3'(group);
            if (lane == 7) assign preferred[lane] = contenders[lane];
            else assign preferred[lane] = contenders[lane] && 3'(lane) >= next_lane[group];
            if (lane == 0) assign winner[lane] = priority_set[lane];
            else assign winner[lane] = priority_set[lane] && !(|priority_set[lane-1:0]);
        end

        always_comb begin
            selected_lane[group] = '0;
            selected_bank[group] = has_lane[group] ? '0 : lane_bank[0];
            group_address[group] = has_lane[group] ? '0 : lane_address[0];
            for (int lane = 0; lane < 8; ++lane) begin
                selected_lane[group] |= {3{winner[lane]}} & 3'(lane);
                selected_bank[group] |= {7{winner[lane]}} & lane_bank[lane];
                group_address[group] |= {12{winner[lane]}} & lane_address[lane];
            end
        end

        always_ff @(posedge clk) begin
            if (reset || initialize) next_lane[group] <= '0;
            else if (accepted[group]) next_lane[group] <= selected_lane[group] + 1'b1;
        end
    end

    for (genvar bank = 0; bank < 99; ++bank) begin : bank_outputs
        localparam int GROUP = (bank % 64) / 8;
        assign selected_valid[bank] = has_lane[GROUP] && selected_bank[GROUP] == 7'(bank);
        assign selected_owner[bank] = selected_lane[GROUP];
        assign selected_address[bank] = group_address[GROUP];
    end
endmodule
