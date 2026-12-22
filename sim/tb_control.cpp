// Wishbone control replay with zero-filled ROMs. This does not test model logits.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include "Vuser_project_wrapper.h"
#include "verilated.h"

enum Register : uint32_t {
    Control = 0x00, Status = 0x04, Prompt = 0x08, ByteOut = 0x0c, Cycles = 0x10,
    Sampled = 0x14, Config = 0x18, RomReads = 0x1c, SramOps = 0x20, Skips = 0x24, Id = 0xfc
};
constexpr uint32_t Busy = 1, Done = 2, PromptReady = 4, ByteValid = 8;
constexpr uint32_t Complete = Done | PromptReady | ByteValid;

[[noreturn]] static void fail(const char* reason, unsigned long long value) {
    std::fprintf(stderr, "FAIL: %s (0x%08llx)\n", reason, value);
    std::exit(EXIT_FAILURE);
}

int main(int argc, char** argv) {
    if (argc != 2) fail("expected variant argument", argc);
    const bool v2 = std::strcmp(argv[1], "v2") == 0;
    Verilated::commandArgs(argc, argv);
    Vuser_project_wrapper dut;
    auto tick = [&](unsigned clocks = 1) {
        while (clocks--) {
            dut.wb_clk_i = 0;
            dut.eval();
            dut.wb_clk_i = 1;
            dut.eval();
        }
    };

    auto transfer = [&](Register reg, bool write, uint32_t data) {
        dut.wbs_cyc_i = dut.wbs_stb_i = 1;
        dut.wbs_we_i = write;
        dut.wbs_sel_i = 0xf;
        dut.wbs_adr_i = 0x30000000u + reg;
        if (write) dut.wbs_dat_i = data;
        for (unsigned i = 0; i < 100; ++i) {
            tick();
            if (dut.wbs_ack_o) break;
        }
        if (!dut.wbs_ack_o) fail("Wishbone ACK timeout at address", dut.wbs_adr_i);
        const uint32_t result = dut.wbs_dat_o;
        dut.wbs_cyc_i = dut.wbs_stb_i = dut.wbs_we_i = 0;
        tick();
        if (dut.wbs_ack_o) fail("Wishbone ACK stuck at address", dut.wbs_adr_i);
        return result;
    };
    auto read = [&](Register reg) { return transfer(reg, false, 0); };
    auto write = [&](Register reg, uint32_t data) { transfer(reg, true, data); };
    auto configure = [&](unsigned count) { write(Config, (1u << 16) | (11u << 8) | count); };

    auto run = [&](unsigned count) {
        configure(count);
        write(Prompt, 0);  // BOS
        write(Control, 1);
        uint32_t status = 0;
        // Bound the wait even if a state transition never occurs.
        for (unsigned poll = 0; poll < 32768; ++poll) {
            tick(64);
            status = read(Status);
            if (status == Complete) return read(Cycles);
            // Also reject overrun, generation error, or idle without completion.
            if (status != (Busy | PromptReady) && status != (Busy | PromptReady | ByteValid))
                fail("unexpected status during run", status);
        }
        fail("timeout waiting for completion, last status", status);
    };

    dut.wb_rst_i = 1;
    dut.wbs_cyc_i = dut.wbs_stb_i = dut.wbs_we_i = dut.wbs_sel_i = 0;
    dut.wbs_adr_i = dut.wbs_dat_i = 0;
    dut.la_data_in[0] = dut.la_oenb[0] = 0;
    dut.io_in = dut.user_clock2 = 0;
    tick(8);
    dut.wb_rst_i = 0;
    tick(6);

    const auto id = read(Id);
    if (id != 0x57313300u) fail("unexpected ID", id);
    if (dut.io_oeb != 0x3fffffffffULL) fail("user GPIO outputs enabled", dut.io_oeb);
    std::printf("PASS Caravel ID=0x%08x (W13) io_oeb=0x%010llx\n", id, (unsigned long long)dut.io_oeb);

    // The prompt queue has one slot. Clear the sticky overrun, then reset.
    if (read(Status) != PromptReady) fail("reset status", 0);
    write(Prompt, 3);
    write(Prompt, 4);
    constexpr uint32_t Overrun = 1u << 4;
    if (read(Status) != Overrun) fail("missing prompt overrun", 0);
    write(Status, Overrun);
    if (read(Status) != 0) fail("prompt overrun did not clear", 0);
    dut.wb_rst_i = 1;
    tick(4);
    dut.wb_rst_i = 0;
    tick(6);

    const auto cold = run(1);
    if (!cold) fail("zero cold cycles", cold);
    const auto rom = read(RomReads), sram = read(SramOps), skipped = read(Skips);
    const auto token = read(Sampled) & 0xfff, byte = read(ByteOut) & 0xff;
    if (cold != (v2 ? 249400u : 506389u)) fail("cold clock count", cold);
    if (rom != (v2 ? 128566u : 257043u)) fail("ROM counter", rom);
    if (sram != 52352 || skipped != 10240) fail("state or skip count", sram);
    if (token || byte) fail("nonzero output from zero ROM", token);
    if (read(Status) != (Done | PromptReady)) fail("FIFO did not drain", 0);

    const auto total = run(2);
    if (total != (v2 ? 495727u : 1009705u)) fail("two-token clock count", total);
    std::printf("PASS %s zero ROM, cold=%u clocks, next=%u clocks, byte=0x%02x\n",
                argv[1], cold, total - cold, byte);

    configure(4);
    write(Control, 1);
    tick(500);
    write(Control, 2);  // STOP leaves two bytes buffered from the previous run.
    tick(10);
    const auto status = read(Status);
    if (status != Complete) fail("unexpected STOP status", status);
    std::printf("PASS STOP/halt control check (status=0x%x)\n", status);
    dut.final();
}
