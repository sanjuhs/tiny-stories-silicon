// Translate the Arty host's binary frames into AXI4-Lite register transactions.
#ifdef W13_HDK
#include "Vcl_w13.h"
using Design = Vcl_w13;
#else
#include "Vvocab_ocl.h"
using Design = Vvocab_ocl;
#endif
#include "verilated.h"
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

enum Register : uint32_t { Id = 0, Status = 4, Start = 8, Activation = 12, Score = 16 };
enum : unsigned { Busy = 1, Valid = 2, Last = 4, Loaded = 8, SlvErr = 2 };
using Request = std::array<uint8_t, 132>;
using Response = std::array<uint8_t, 16387>;

[[noreturn]] static void fail(const char* message, uint32_t detail = 0) {
    std::fprintf(stderr, "OCL failure: %s (0x%08x)\n", message, detail);
    std::exit(1);
}

struct Bus {
    Design d;
#ifdef W13_HDK
    CData& clk = d.clk_main_a0;
    void set_reset(bool held) { d.rst_main_n = !held; }
#else
    CData& clk = d.clk;
    void set_reset(bool held) { d.reset = held; }
#endif
    unsigned cycles = 0, reads = 0, writes = 0;

    void settle() { clk = 0; d.eval(); }
    void tick(unsigned count = 1) {
        while (count--) {
            settle();
            clk = 1;
            d.eval();
            ++cycles;
        }
    }
    void wait_high(const CData& signal) {
        settle();
        for (int i = 0; !signal; ++i) {
            if (i == 64) fail("AXI handshake timeout", cycles);
            tick();
        }
    }
    void reset() {
        d.ocl_cl_awvalid = d.ocl_cl_wvalid = d.ocl_cl_bready = 0;
        d.ocl_cl_arvalid = d.ocl_cl_rready = 0;
        set_reset(true);
        tick(3);
        set_reset(false);
        tick();
        if (d.cl_ocl_rvalid || d.cl_ocl_bvalid) fail("response survived reset");
    }
    void write(uint32_t address, uint32_t data, unsigned strobe = 15, unsigned expected = 0) {
        // Rotate between simultaneous, address-first, and data-first delivery.
        unsigned order = writes++ % 3;
        d.ocl_cl_awaddr = address;
        d.ocl_cl_wdata = data;
        d.ocl_cl_wstrb = strobe;
        bool aw = false, w = false;
        for (unsigned i = 0; !aw || !w; ++i) {
            if (i == 64) fail("write channel timeout", address);
            d.ocl_cl_awvalid = !aw && (order != 2 || i >= 3);
            d.ocl_cl_wvalid = !w && (order != 1 || i >= 3);
            settle();
            if (d.cl_ocl_bvalid) fail("premature write response", address);
            aw |= d.ocl_cl_awvalid && d.cl_ocl_awready;
            w |= d.ocl_cl_wvalid && d.cl_ocl_wready;
            tick();
            // Consumed channel inputs are no longer guaranteed stable.
            if (aw) d.ocl_cl_awaddr = ~address;
            if (w) { d.ocl_cl_wdata = ~data; d.ocl_cl_wstrb = 0; }
        }
        d.ocl_cl_awvalid = d.ocl_cl_wvalid = 0;
        wait_high(d.cl_ocl_bvalid);
        for (unsigned i = 0; ; ++i) {
            if (!d.cl_ocl_bvalid || d.cl_ocl_bresp != expected) fail("bad or unstable BRESP", address);
            if (i == writes % 4) break;
            tick();
        }
        d.ocl_cl_bready = 1;
        tick();
        d.ocl_cl_bready = 0;
        if (d.cl_ocl_bvalid) fail("duplicate write response", address);
    }
    uint32_t read(uint32_t address, unsigned expected = 0, unsigned extra_stall = 0) {
        d.ocl_cl_araddr = address;
        d.ocl_cl_arvalid = 1;
        wait_high(d.cl_ocl_arready);
        tick();
        d.ocl_cl_arvalid = 0;
        d.ocl_cl_araddr = ~address;
        wait_high(d.cl_ocl_rvalid);
        const uint32_t data = d.cl_ocl_rdata;
        const unsigned stall = extra_stall + (++reads % 4);
        for (unsigned i = 0; ; ++i) {
            if (!d.cl_ocl_rvalid || d.cl_ocl_rresp != expected || d.cl_ocl_rdata != data)
                fail("bad or unstable read response", address);
            if (i == stall) break;
            tick();
        }
        d.ocl_cl_rready = 1;
        tick();
        d.ocl_cl_rready = 0;
        if (d.cl_ocl_rvalid) fail("duplicate read response", address);
        return data;
    }
    void status(unsigned expected) {
        const auto value = read(Status);
        if (value != expected) fail("unexpected status", value);
    }

    void check_bus() {
        reset();
#ifdef W13_HDK
        if (!d.cl_sh_id0 || !d.cl_sh_id1 || d.cl_sh_status0 != 0x57313346)
            fail("unexpected HDK status or IDs");
        std::fprintf(stderr, "PASS F2 CL ports, main reset, IDs and status (no PCIe model)\n");
#endif
        if (read(Id) != 0x57313346) fail("bad ID");
        status(0);
        for (unsigned a : {Start, Activation, Score, Register(1), Register(0x100)}) read(a, SlvErr);
        for (unsigned a : {Id, Status, Score, Register(13), Register(0x108)}) write(a, 0, 15, SlvErr);
        for (unsigned s = 0; s < 16; ++s)
            if (s != 1 && s != 15) write(Activation, 0, s, SlvErr);
        write(Start, 0, 1, SlvErr);
        for (unsigned i = 0; i < 127; ++i) write(Activation, 0xffffff80, i & 1 ? 15 : 1);
        write(Start, 0, 15, SlvErr);
        status(0);
        write(Activation, 0);
        write(Activation, 0, 1, SlvErr);
        for (unsigned s = 0; s < 16; ++s)
            if (s != 1 && s != 15) write(Start, 0, s, SlvErr);
        write(Start, 32, 15, SlvErr);
        status(Loaded);
        write(Start, 31, 1);
        write(Activation, 0, 15, SlvErr);
        read(Score, SlvErr);
        // Hold RREADY low across the transition to the first available score.
        if (read(Status, 0, 600) != Busy) fail("bad initial busy state");
        status(Busy | Valid);
        reset();
        status(0);
        read(Score, SlvErr);
        std::fprintf(stderr, "PASS OCL reset, decode, strobes, split writes and backpressure\n");
    }

    Response project(const Request& req) {
        cycles = reads = writes = 0;
        uint8_t checksum = 0;
        for (unsigned i = 2; i < req.size(); ++i) checksum ^= req[i];
        if (req[0] != 0xa5 || req[1] != 0x5a || req[2] > 31 || checksum) fail("invalid request");
        for (unsigned i = 0; i < 128; ++i) write(Activation, req[3 + i], i & 1 ? 1 : 15);
        status(Loaded);
        write(Start, req[2]);
        write(Start, req[2], 15, SlvErr);
        Response out{0x5a, 0xa5};
        for (unsigned row = 0; row < 4096; ++row) {
            tick(500);  // Skip most of the 128-column dot before polling.
            for (unsigned polls = 0; ; ++polls) {
                if (polls == 64) fail("score timeout", row);
                auto flags = read(Status);
                if (flags == (Busy | Valid | (row == 4095 ? Last : 0))) break;
                if (flags != Busy) fail("unexpected row status", flags);
                tick(8);
            }
            auto score = read(Score);
            for (unsigned b = 0; b < 4; ++b) {
                auto& byte = out[2 + 4 * row + b];
                byte = uint8_t(score >> (8 * b));
                out.back() ^= byte;
            }
        }
        status(0);
        return out;
    }
};

#ifndef W13_SDK_TEST
int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Bus bus;
    bus.check_bus();
    Request req;
    for (unsigned request = 1; ; ++request) {
        auto n = std::fread(req.data(), 1, req.size(), stdin);
        if (n == 0 && std::feof(stdin)) break;
        if (n != req.size()) fail("truncated request");
        const auto out = bus.project(req);
        std::fprintf(stderr, "OCL request=%u cycles=%u reads=%u writes=%u transactions=%u scores=4096\n",
                     request, bus.cycles, bus.reads, bus.writes, bus.reads + bus.writes);
        if (std::fwrite(out.data(), 1, out.size(), stdout) != out.size() || std::fflush(stdout))
            fail("cannot return response");
    }
    bus.d.final();
}
#endif
