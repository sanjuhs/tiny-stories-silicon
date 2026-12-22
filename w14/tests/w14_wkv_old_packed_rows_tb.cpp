#include "Vw14_wkv_old_packed_rows.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>

namespace {
constexpr unsigned width = 16;
constexpr std::array<uint16_t, width> scales{
    0x0000, 0x8000, 0x0001, 0x007f, 0x0080, 0x0081, 0x03ff, 0x0400,
    0x0401, 0x1000, 0x3455, 0x3c00, 0x4000, 0x7000, 0x77ff, 0x7bff
};

struct Fixture {
    unsigned precision;
    std::array<uint32_t, 56> packed{};
    std::array<uint32_t, 256> expected{};
    bool clipped = false;
};

void require(bool condition, const char* error) {
    if (!condition) throw std::runtime_error(error);
}

Fixture fixture(unsigned bits) {
    Fixture result{bits};
    const unsigned mask = (1u << bits) - 1;
    for (unsigned col = 0; col < width; ++col) {
        const uint16_t half = scales[col];
        const int exponent = (half >> 10) & 31;
        const unsigned mantissa = half & 1023;
        const double scale = exponent == 0 ? std::ldexp(double(mantissa), -8) :
                             std::ldexp(double(mantissa + 1024), exponent - 9);
        const unsigned scale_word = bits == 5 ? 6 * (col / 2) + 5 : 48 + col / 2;
        result.packed[scale_word] |= uint32_t(half) << (16 * (col % 2));
        for (unsigned row = 0; row < width; ++row) {
            const int code = int((row * 13 + col * 7 + 5) & mask) - (1 << (bits - 1));
            const unsigned encoded = unsigned(code) & mask;
            const double raw = std::nearbyint(double(code) * scale);
            const double clipped = std::clamp(raw, -2147483648.0, 2147483647.0);
            result.clipped = result.clipped || clipped != raw;
            result.expected[row * width + col] = uint32_t(static_cast<int32_t>(clipped));
            const unsigned word = bits == 5 ? 6 * (col / 2) : 3 * col;
            const unsigned offset = bits * row + (bits == 5 && col % 2 ? 80 : 0);
            for (unsigned bit = 0; bit < bits; ++bit)
                result.packed[word + (offset + bit) / 32] |= uint32_t((encoded >> bit) & 1) << ((offset + bit) % 32);
        }
    }
    return result;
}

class Bench {
public:
    Bench() {
        dut.clk = 0;
        dut.reset = 1;
        dut.start_valid = dut.next_row_allowed = dut.row_ready = dut.done_ready = 0;
        dut.q5_state = dut.state_base = 0;
        dut.mem_req_ready = dut.mem_resp_valid = dut.mem_resp_error = dut.mem_read_data = 0;
        tick();
        dut.reset = 0;
        tick();
    }

    void replay(const Fixture& data, bool stalls, unsigned expected_reads, bool error,
                unsigned base = 7112, bool transport_error = false) {
        dut.q5_state = data.precision == 5;
        dut.state_base = base;
        dut.start_valid = 1;
        dut.eval();
        require(dut.start_ready, "Compact decoder did not return to idle");
        tick();
        dut.start_valid = 0;
        unsigned reads = 0, rows = 0, swaps = 0, delay = 0;
        uint32_t response = 0;
        bool pending = false;
        for (unsigned cycle = 1; cycle < 10000; ++cycle) {
            dut.next_row_allowed = !stalls || cycle % 7 != 2;
            dut.row_ready = !stalls || cycle % 17 > 6;
            dut.mem_resp_valid = pending && delay == 0;
            dut.mem_resp_error = transport_error && dut.mem_resp_valid && reads == expected_reads;
            dut.mem_read_data = dut.mem_resp_valid ? response : 0x01234567;
            dut.mem_req_ready = 0;
            dut.eval();
            const bool retire = dut.mem_resp_valid && dut.mem_resp_ready;
            dut.mem_req_ready = (!pending || retire) && (!stalls || cycle % 11 > 3);
            dut.eval();
            if (retire) pending = false;
            if (dut.mem_req_valid && dut.mem_req_ready) {
                require(!pending && reads < expected_reads && dut.mem_addr == base + reads,
                        "Wrong packed read sequence or unexpected successor after a transport error");
                response = data.packed[reads++];
                pending = true;
                swaps += retire;
                delay = stalls ? 1 + (cycle % 4) : 1;
            }
            if (dut.row_valid) {
                require(!error && rows < width && dut.row_index == rows, "Unexpected old row result");
                for (unsigned col = 0; col < width; ++col)
                    require(dut.row_values[col] == data.expected[width * rows + col], "Binary16 decode mismatch");
                if (dut.row_ready) ++rows;
            }
            if (dut.done_valid) {
                require(!pending && reads == expected_reads && bool(dut.done_error) == error,
                        "Unexpected compact decoder completion");
                if (!error)
                    require(rows == width && bool(dut.saturated) == data.clipped && swaps > 0,
                            "Missing saturated, valid-row, or simultaneous SRAM coverage");
                dut.done_ready = 1;
                tick();
                dut.done_ready = 0;
                return;
            }
            tick();
            if (delay) --delay;
        }
        throw std::runtime_error("Compact corner decoder timed out");
    }

private:
    Vw14_wkv_old_packed_rows dut;

    void tick() {
        dut.clk = 0;
        dut.eval();
        dut.clk = 1;
        dut.eval();
    }
};
}  // namespace

int main() {
    try {
        Bench bench;
        for (unsigned bits : {5u, 6u}) {
            auto data = fixture(bits);
            require(data.clipped, "The corner fixture did not reach saturation");
            const unsigned words = bits == 5 ? 48 : 56;
            const unsigned scale_word = bits == 5 ? 5 : 48;
            bench.replay(data, false, words, false, 7168 - words);
            bench.replay(data, true, words, false);
            bench.replay(data, true, 0, true, 7169 - words);
            data.packed[scale_word] = 0x7c018001;
            bench.replay(data, true, words, true);
            bench.replay(fixture(bits), true, scale_word + 1, true, 7112, true);
            bench.replay(fixture(bits), false, words, false);
            std::cout << "PASS Q" << bits
                      << " exact IEEE binary16 subnormal, sign, round-to-even, clip, invalid scale and span recovery\n";
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
}
