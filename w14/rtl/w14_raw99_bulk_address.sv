// Map aligned virtual bulk words from the frozen FFN960 raw99 layout.
// The rank and vocabulary head retain their dedicated packet address map.
module w14_raw99_bulk_address #(
    parameter bit ROTATE_STRIPE = 0
) (
    input  logic [18:0] virtual_word,
    output logic valid,
    output logic [6:0] bank,
    output logic [11:0] word_address
);
    localparam logic [18:0] HEAD_SUFFIX = 19'(284328 / 4);
    localparam logic [18:0] WIDE_STRIPE = 19'(904872 / 4);
    localparam logic [18:0] TAIL_32 = 19'(1429160 / 4);
    localparam logic [18:0] TAIL_16 = 19'(1495720 / 4);
    localparam logic [18:0] TAIL_8 = 19'(1529000 / 4);
    localparam logic [18:0] END_WORD = TAIL_8 + 19'd3899;

    logic [18:0] offset;
    logic [4:0] wide_bank;

    always_comb begin
        valid = 1'b1;
        offset = '0;
        wide_bank = '0;
        bank = '0;
        word_address = '0;

        if (virtual_word < HEAD_SUFFIX || virtual_word >= END_WORD) begin
            valid = 1'b0;
        end else if (virtual_word < WIDE_STRIPE) begin
            offset = virtual_word - HEAD_SUFFIX;
            bank = {1'b0, offset[5:0]};
            // The eight head side-table banks reserve additional packet space.
            word_address = (offset[5:3] == 0 ? 12'd1672 : 12'd1152) + offset[17:6];
        end else if (virtual_word < TAIL_32) begin
            offset = virtual_word - WIDE_STRIPE;
            word_address = offset[16:5];
            wide_bank = offset[4:0] + (ROTATE_STRIPE ? word_address[4:0] : 5'd0);
            bank = {2'b10, wide_bank};
        end else if (virtual_word < TAIL_16) begin
            offset = virtual_word - TAIL_32;
            bank = 7'd8 + {2'b0, offset[4:0]};
            word_address = 12'd3576 + offset[16:5];
        end else if (virtual_word < TAIL_8) begin
            offset = virtual_word - TAIL_16;
            bank = 7'd40 + {3'b0, offset[3:0]};
            word_address = 12'd3576 + offset[15:4];
        end else begin
            offset = virtual_word - TAIL_8;
            bank = 7'd56 + {4'b0, offset[2:0]};
            word_address = 12'd3576 + offset[14:3];
        end
    end
endmodule
