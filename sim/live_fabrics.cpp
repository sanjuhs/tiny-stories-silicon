// Binary stream: four little-endian uint32 fields followed by cols signed
// bytes. Return rows signed int32 dot products in the same byte order.
#include "Vlive_fabrics.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <vector>

[[noreturn]] static void fail(const char *reason) {
    std::fprintf(stderr, "W13 fabrics: %s\n", reason);
    std::exit(1);
}

static uint32_t load(const uint8_t *p) {
    return p[0] | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}

static void tick(Vlive_fabrics &d, bool response) {
    d.clk = 0;
    d.eval();
    if (d.req_valid && !d.ready) fail("unexpected request stall");
    d.clk = 1;
    d.eval();
    if (d.mismatch) fail("baseline, tiled and V2 disagree");
    if (d.valid != response) fail("unexpected response timing");
}

int main() {
    // Keep all simulator diagnostics off the binary reply stream.
    FILE *reply = fdopen(dup(STDOUT_FILENO), "wb");
    if (!reply || dup2(STDERR_FILENO, STDOUT_FILENO) < 0) fail("cannot open reply stream");
    Vlive_fabrics d;
    d.rst_n = d.req_valid = d.clear_acc = d.mode_int8 = 0;
    d.word_addr = 0;
    d.act_vec = 0;
    tick(d, false);
    d.rst_n = 1;
    uint8_t h[16];
    for (;;) {
        size_t n = std::fread(h, 1, sizeof h, stdin);
        if (!n && std::feof(stdin)) break;
        if (n != sizeof h) fail("truncated header");
        uint32_t offset = load(h), rows = load(h+4), cols = load(h+8), bits = load(h+12);
        if (bits != 4 && bits != 8) fail("expected INT4 or INT8");
        uint32_t width = 32 / bits, beats = cols / width;
        if (!rows || rows % 8 || !cols || cols % width ||
            offset + uint64_t(rows/8) * beats > 32768) fail("invalid matrix bounds");

        std::vector<uint8_t> x(cols), y(rows * 4);
        if (std::fread(x.data(), 1, cols, stdin) != cols) fail("truncated input");
        std::vector<uint64_t> act(beats);
        for (uint32_t j = 0; j < cols; ++j)
            act[j/width] |= uint64_t(x[j]) << (8 * (j % width));

        d.mode_int8 = bits == 8;
        for (uint32_t row = 0; row < rows; row += 8) {
            // Overlap clear with the first request. Each subsequent request
            // consumes the previous response. Drain the final dot in two clocks.
            for (uint32_t j = 0; j < beats; ++j) {
                d.word_addr = offset++;
                d.req_valid = 1;
                d.clear_acc = j == 0;
                tick(d, false);
                d.req_valid = d.clear_acc = 0;
                tick(d, true);
                d.act_vec = act[j];
            }
            tick(d, false);
            tick(d, false);
            for (uint32_t k = 0; k < 8; ++k)
                for (unsigned b = 0; b < 4; ++b)
                    y[4*(row+k)+b] = uint8_t(d.sums[k] >> (8*b));
        }
        if (std::fwrite(y.data(), 1, y.size(), reply) != y.size() || std::fflush(reply))
            fail("reply write failed");
    }
    d.final();
    std::fclose(reply);
}
