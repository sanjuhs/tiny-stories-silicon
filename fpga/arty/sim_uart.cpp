// Drive the Arty top-level pins. stdin and stdout carry the exact host frames.
#include "Varty_top.h"
#include "verilated.h"
#include <array>
#include <cstdio>
#include <cstdlib>

static constexpr unsigned clocks = 100;
using Request = std::array<unsigned char, 132>;
using Response = std::array<unsigned char, 16387>;

[[noreturn]] static void fail(const char* message) {
    std::fprintf(stderr, "UART simulation failed: %s\n", message);
    std::exit(1);
}

struct Link {
    Varty_top dut;
    Response response{};
    unsigned received = 0, delay = 0, bit = 0, value = 0;
    unsigned cycle = 0;
    bool trace = false;
    unsigned previous = 3;

    void tick() {
        dut.clk = 0; dut.eval();
        dut.clk = 1; dut.eval();
        ++cycle;
        if (trace && (cycle <= 3000 || received < 3)) {
            const unsigned pins = unsigned(dut.rx) * 2 + dut.tx;
            if (pins != previous && (cycle <= 3000 || (pins ^ previous) & 1))
                std::fprintf(stderr, "PINS %u %u %u\n", cycle, dut.rx, dut.tx);
            previous = pins;
        }
        // Decode the wire continuously, including while still driving RX.
        if (!delay) {
            if (!dut.tx && !dut.btn0) {
                bit = value = 0;
                delay = clocks / 2;
            }
        } else if (--delay == 0) {
            if (bit == 0) {
                if (dut.tx) fail("invalid start");
            } else if (bit <= 8) {
                value |= unsigned(dut.tx) << (bit - 1);
            } else {
                if (!dut.tx || received == response.size()) fail("bad stop or extra byte");
                response[received++] = value;
                return;
            }
            ++bit;
            delay = clocks;
        }
    }

    void drive(unsigned level, unsigned cycles) {
        dut.rx = level;
        while (cycles--) tick();
    }

    void send(const Request& frame) {
        received = 0;
        for (auto byte : frame) {
            drive(0, clocks);
            for (unsigned i = 0; i < 8; ++i) drive((byte >> i) & 1, clocks);
            drive(1, clocks);
        }
    }
};

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Link io;
    io.dut.btn0 = 1;
    io.drive(1, 16);
    io.dut.btn0 = 0;
    io.drive(1, clocks);
    Request req{0xa5, 0x5a};
    req.back() = 1;  // Corrupt XOR. No scores may escape.
    io.send(req);
    io.drive(1, 2 * clocks);
    if (io.received || io.delay || io.dut.led != 9) fail("corrupt packet was accepted");
    const bool stats = std::getenv("W13_UART_STATS") != nullptr;
    io.trace = stats;
    for (;;) {
        auto n = std::fread(req.data(), 1, req.size(), stdin);
        if (n == 0 && std::feof(stdin)) break;
        if (n != req.size()) fail("truncated request");
        io.cycle = 0;
        io.send(req);
        unsigned budget = 22'000'000;
        while (io.received < io.response.size() && --budget) io.tick();
        if (!budget) fail("no complete response within 220 ms of simulated time");
        io.drive(1, clocks);
        if (io.dut.led != 5 || io.delay) fail("unexpected completion state");
        if (stats) std::fprintf(stderr, "UART %u\n", io.cycle);
        io.trace = false;
        if (std::fwrite(io.response.data(), 1, io.response.size(), stdout) != io.response.size())
            fail("cannot return response");
        std::fflush(stdout);
    }
    io.dut.final();
}
