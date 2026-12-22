// The owner may change the shared phase counts only while this bank is idle.
// Address and read phase lengths must be positive. A response handoff consumes
// an extra interface clock beyond the programmed physical capture interval.
module w8_x32_programmable_rom_read #(
    parameter bit DIRECT_CAPTURE = 0
) (
    input  logic clk, reset,
    input  logic [3:0] address_cycles, release_cycles, read_cycles,
    input  logic req_valid,
    output logic req_ready,
    input  logic [11:0] req_address,
    output logic resp_valid,
    input  logic resp_ready,
    output logic [31:0] resp_word,
    output logic [11:0] bank_address,
    output logic physical_busy, eval_phase, read_phase,
    input  logic [31:0] bank_dout
);
    typedef enum logic [2:0] {IDLE, ADDRESS, RELEASE, READ, RESPONSE} phase_t;
    phase_t phase;
    logic [3:0] countdown;
    wire capture = read_phase && countdown == 1;

    assign req_ready = !reset && address_cycles != 0 && read_cycles != 0 &&
                       (phase == IDLE || (phase == RESPONSE && (DIRECT_CAPTURE || resp_ready)));
    assign physical_busy = !reset && (phase == ADDRESS || phase == RELEASE || phase == READ);
    assign eval_phase = !reset && (phase == RELEASE || phase == READ);
    assign read_phase = !reset && phase == READ;

    always_ff @(posedge clk) begin
        if (reset) begin
            phase <= IDLE;
            countdown <= 0;
        end else if (req_valid && req_ready) begin
            phase <= ADDRESS;
            countdown <= address_cycles;
        end else begin
            case (phase)
                ADDRESS: begin
                    countdown <= countdown - 1'b1;
                    if (countdown == 1) begin
                        countdown <= release_cycles == 0 ? read_cycles : release_cycles;
                        phase <= release_cycles == 0 ? READ : RELEASE;
                    end
                end
                RELEASE: begin
                    countdown <= countdown - 1'b1;
                    if (countdown == 1) begin
                        countdown <= read_cycles;
                        phase <= READ;
                    end
                end
                READ: begin
                    countdown <= countdown - 1'b1;
                    if (countdown == 1) phase <= RESPONSE;
                end
                RESPONSE: if (resp_ready) phase <= IDLE;
                default: ;
            endcase
        end
    end
    // The idle physical address has a defined reset value.
    always_ff @(posedge clk) begin
        if (reset) bank_address <= 0;
        else if (req_valid && req_ready) bank_address <= req_address;
    end

    if (DIRECT_CAPTURE) begin : direct_capture
        // The caller reserves storage before the request. RESPONSE remains a
        // handoff state so the earliest next request edge stays the same.
        assign resp_valid = capture;
        assign resp_word = bank_dout;
        `ifndef SYNTHESIS
        always_ff @(posedge clk) begin
            if (resp_valid) assert (resp_ready)
                else $fatal(1, "Direct ROM capture requires reserved response storage");
        end
        `endif
    end else begin : registered_response
        assign resp_valid = !reset && phase == RESPONSE;
        always_ff @(posedge clk) begin
            if (capture) resp_word <= bank_dout;
        end
    end
endmodule
