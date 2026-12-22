// Drive the real Wishbone and memory pins. No trained image is used here.
#include "Vw14_caravel_core.h"
#include "verilated.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {
constexpr uint32_t control = 0x30000000, status = control + 4, seed = control + 8;
constexpr unsigned state_words = 4 * (48 * 16 + 97) + 2 * (56 * 16 + 97);

void check(bool good, const char* why) {
    if (!good) {
        std::fprintf(stderr, "FAIL %s\n", why);
        std::exit(1);
    }
}

struct Bench {
    Vw14_caravel_core d;
    unsigned clocks = 0, writes = 0;
    bool outstanding = false, launched = false;

    void tick(bool fault = false) {
        d.wb_clk_i = 0;
        d.mem_req_ready = !outstanding && clocks % 5 != 0;
        d.mem_resp_valid = outstanding && clocks % 7 != 0;
        d.mem_resp_error = fault && d.mem_resp_valid;
        d.eval();
        bool accept = d.mem_req_valid && d.mem_req_ready;
        bool reply = d.mem_resp_valid && d.mem_resp_ready;
        if (accept) {
            check(d.mem_req_write && d.mem_req_enable == UINT32_MAX, "expected full-word clear");
            check(writes < state_words && d.mem_req_address == writes && !d.mem_req_data,
                  "out-of-order, nonzero or excess state clear");
            ++writes;
        }
        if (!d.wb_rst_i && (d.bank_start[0] || d.bank_start[1] || d.bank_start[2] || d.bank_start[3])) {
            check(writes == state_words && !outstanding, "ROM read before state clear completed");
            launched = true;
        }
        d.wb_clk_i = 1;
        d.eval();
        outstanding = accept || (outstanding && !reply);
        ++clocks;
    }

    uint32_t transfer(uint32_t address, bool write = false, uint32_t value = 0, unsigned select = 15) {
        d.wbs_cyc_i = d.wbs_stb_i = 1;
        d.wbs_we_i = write;
        d.wbs_adr_i = address;
        d.wbs_dat_i = value;
        d.wbs_sel_i = select;
        tick();
        check(d.wbs_ack_o, "no Wishbone acknowledgement");
        auto result = d.wbs_dat_o;
        tick();
        d.wbs_cyc_i = d.wbs_stb_i = 0;
        tick();
        check(!d.wbs_ack_o, "stuck Wishbone acknowledgement");
        return result;
    }

    void reset() {
        writes = 0;
        outstanding = launched = false;
        d.wb_rst_i = 1;
        d.wbs_cyc_i = d.wbs_stb_i = d.wbs_we_i = 0;
        d.mem_resp_data = 0;
        for (int i = 0; i < 99; ++i) d.bank_dout[i] = 0;
        for (int i = 0; i < 5; ++i) tick();
        d.wb_rst_i = 0;
        check(transfer(status) == 4 && transfer(seed) == 1, "unexpected reset registers");
    }
};
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Bench b;
    b.reset();
    b.transfer(seed, true, 0xaabbccdd, 10);
    check(b.transfer(seed) == 0xaa00cc01, "seed byte enables");
    b.transfer(control, true, 1);
    for (int i = 0; i < 100 && !b.d.generation_error; ++i) b.tick(true);
    check(b.writes == 1 && b.d.generation_error && !b.launched, "SRAM fault did not abort generation");

    b.reset();
    b.transfer(control, true, 1);
    check((b.transfer(status) & 1) != 0, "missing busy flag");
    for (int i = 0; i < 40000 && !b.launched; ++i) b.tick();
    check(b.launched && b.d.story_busy && !b.d.generation_error, "no first ROM request");
    std::printf("PASS W14 Wishbone, SRAM fault, reset, %u state clears, first ROM request\n", b.writes);
    b.d.final();
}
