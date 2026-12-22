#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "Vw14_activation_quantize_stream.h"
using DUT = Vw14_activation_quantize_stream;
namespace {
struct Sample {
    uint32_t value, peak;
    uint8_t expected;
};

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

Sample reference(uint32_t value, uint32_t peak) {
    const bool negative = value >> 31;
    const uint32_t magnitude = negative ? 0u - value : value;
    if (!magnitude) return {value, peak, 0};
    unsigned result = 127;
    if (magnitude < peak) {
        const uint64_t numerator = uint64_t(magnitude) * 127;
        const uint64_t remainder = numerator % peak;
        result = numerator / peak;
        if (remainder * 2 > peak || (remainder * 2 == peak && (result & 1))) ++result;
    }
    return {value, peak, static_cast<uint8_t>(negative ? 0u - result : result)};
}

void tick(DUT& dut) {
    dut.clk = 1;
    dut.eval();
    dut.clk = 0;
    dut.eval();
}

void reset(DUT& dut) {
    dut.value_valid = dut.code_ready = 0;
    dut.clk = 0;
    dut.reset = 1;
    dut.eval();
    tick(dut);
    dut.reset = 0;
    dut.eval();
}

unsigned replay(DUT& dut, const std::vector<Sample>& data, bool stalled) {
    unsigned sent = 0, received = 0;
    bool offering = false, held = false;
    uint8_t held_code = 0;
    for (unsigned elapsed = 0; elapsed < data.size()*24 + 64; ++elapsed) {
        if (!offering) offering = sent < data.size() && (!stalled || elapsed % 11 != 4);
        dut.value_valid = offering;
        if (offering) {
            dut.value_q16 = data.at(sent).value;
            dut.peak_q16 = data.at(sent).peak;
        }
        dut.code_ready = !stalled || elapsed % 17 < 11;
        dut.eval();
        if (held) check(dut.code_valid && dut.code_i8 == held_code, "Backpressure changed valid result");
        if (dut.code_valid) {
            check(received < sent, "Output appeared without a matching request");
            if (dut.code_i8 != data.at(received).expected) {
                const auto& sample = data.at(received);
                std::cerr << "index=" << received << " input=" << sample.value << " peak=" << sample.peak
                          << " actual=" << unsigned(dut.code_i8) << " expected=" << unsigned(sample.expected) << '\n';
                throw std::runtime_error("Incorrect code or output order");
            }
            if (dut.code_ready) ++received;
        }
        held = dut.code_valid && !dut.code_ready;
        held_code = dut.code_i8;
        if (offering && dut.value_ready) {
            ++sent;
            offering = false;
        }
        tick(dut);
        if (received == data.size()) {
            check(sent == received && !dut.code_valid, "Unexpected extra code after replay");
            return elapsed + 1;
        }
    }
    throw std::runtime_error("Quantizer replay timed out");
}

void reset_with_pending(DUT& dut) {
    dut.value_valid = 1;
    dut.value_q16 = -5u;
    dut.peak_q16 = 254;
    tick(dut);
    reset(dut);
    dut.code_ready = 1;
    for (unsigned cycle = 0; cycle < 24; ++cycle) {
        check(!dut.code_valid, "Reset left an old queued code");
        tick(dut);
    }
}
}  // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    try {
        std::vector<Sample> actual, limits;
        for (int i = -480; i < 480; ++i)
            actual.push_back(reference(uint32_t(i * 17), 480 * 17));
        for (const uint32_t peak : {0u, 1u, 2u, 254u, 1024u, 383190u, 0x7fffffffu, 0x80000000u, 0xffffffffu}) {
            for (const uint32_t value : {0u,1u,3u,5u,7u,-1u,-3u,-5u,-7u,peak,-peak,0x80000000u,0x7fffffffu})
                limits.push_back(reference(value, peak));
        }
        uint32_t state = 3770658941u;
        auto random_word = [&] {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            return state;
        };
        for (unsigned i = 0; i < 12000; ++i) {
            const uint32_t value = random_word();
            const uint32_t peak = random_word();
            limits.push_back(reference(value, peak));
        }
        DUT dut;
        reset(dut);
        const auto clean = replay(dut, actual, false);
        reset_with_pending(dut);
        const auto stalled = replay(dut, actual, true);
        const auto stress = replay(dut, limits, true);
        std::cout << "PASS synthetic FFN960 bytes=" << actual.size() << " clean=" << clean << " stalled=" << stalled
                  << " exact boundary/random cases=" << limits.size() << " boundary clocks=" << stress << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
