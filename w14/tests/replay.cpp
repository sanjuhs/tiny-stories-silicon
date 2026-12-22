#include "Vw14_caravel_core_sram_fixture.h"
#include "Vw14_caravel_core_sram_fixture___024root.h"
using Dut = Vw14_caravel_core_sram_fixture;
#define W14_SIGNAL(name) w14_caravel_core_sram_fixture__DOT__core__DOT__ ## name
#include "verilated.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <stdexcept>
#include <vector>

namespace {
constexpr unsigned wb_control = 0x30000000;
constexpr unsigned wb_status = wb_control + 4;
constexpr unsigned wb_output = wb_control + 16;

std::vector<uint8_t> read_file(const char* path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error(path);
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

uint32_t word(const std::vector<uint8_t>& data, size_t index) {
    uint32_t value = 0;
    for (unsigned byte = 0; byte < 4; ++byte) value |= uint32_t(data.at(index * 4 + byte)) << (byte * 8);
    return value;
}

class Bench {
public:
    Bench(VerilatedContext& context, const std::vector<uint8_t>& image)
        : dut(&context), image(image) {
        dut.wb_clk_i = 0;
        dut.wb_rst_i = 1;
        dut.wbs_cyc_i = dut.wbs_stb_i = dut.wbs_we_i = 0;
        dut.wbs_adr_i = dut.wbs_dat_i = 0;
        dut.wbs_sel_i = 15;
        dut.bank_dout = {};
        dut.eval();
        edge();
        edge();
        dut.wb_rst_i = 0;
    }

    void run(const std::vector<uint8_t>& ffn, const std::vector<uint8_t>& head,
             const std::vector<uint8_t>& bytes, const std::vector<uint8_t>& story, unsigned limit) {
        if (image.size() != 99 * 16384 || ffn.size() != 6 * 2 * 256 * 4 ||
            head.size() != 4608 * 4 || bytes.empty()) throw std::runtime_error("Invalid replay input size");
        rom_reads = sram_accesses = 0;
        wishbone(wb_control, true, 1);
        const unsigned story_start = cycle;
        auto& signals = *dut.rootp;
        unsigned embed_clock = 0, seen = 0, blocks = 0;
        while (seen < 4096 && cycle - story_start < 12000000) {
            dut.eval();
            if (dut.generation_error || (signals.W14_SIGNAL(attention_done) && signals.W14_SIGNAL(attention_error)))
                throw std::runtime_error("Core error at block " + std::to_string(signals.W14_SIGNAL(block_index)) +
                    ", attention phase " + std::to_string(signals.W14_SIGNAL(attention__DOT__phase)) +
                    ", head " + std::to_string(signals.W14_SIGNAL(attention__DOT__head_index)) +
                    ", clock " + std::to_string(cycle - story_start));
            if (signals.W14_SIGNAL(datapath__DOT__stage_start) &
                signals.W14_SIGNAL(datapath__DOT__stage_ready) & 1) embed_clock = cycle;
            if (signals.W14_SIGNAL(attention_done) && signals.W14_SIGNAL(block_index) == blocks) {
                for (unsigned channel = 0; channel < 256; ++channel) {
                    const auto actual = sram_word(5511 + channel);
                    const auto expected = word(ffn, 512 * blocks + channel);
                    if (actual != expected)
                        throw std::runtime_error("Attention residual mismatch at block " + std::to_string(blocks) +
                            " channel " + std::to_string(channel) + " actual " + std::to_string(int32_t(actual)) +
                            " expected " + std::to_string(int32_t(expected)));
                }
                std::cout << "attention block=" << blocks << " bit-exact clock=" << cycle - story_start << std::endl;
                ++blocks;
            }
            if (signals.W14_SIGNAL(datapath__DOT__logit_valid) &&
                signals.W14_SIGNAL(datapath__DOT__logit_ready)) {
                const auto actual = signals.W14_SIGNAL(datapath__DOT__logit_q16);
                if (signals.W14_SIGNAL(datapath__DOT__logit_token) != seen ||
                    signals.W14_SIGNAL(datapath__DOT__logit_last) != (seen == 4095) ||
                    actual != word(head, 512 + seen))
                    throw std::runtime_error("Logit differs from the frozen software at row " + std::to_string(seen));
                ++seen;
            }
            step();
        }
        const unsigned last_logit = cycle;
        if (blocks != 6 || seen != 4096 || !embed_clock) {
            throw std::runtime_error("Autonomous BOS timed out at block " + std::to_string(blocks) +
                ", attention phase " + std::to_string(signals.W14_SIGNAL(attention__DOT__phase)) +
                ", head " + std::to_string(signals.W14_SIGNAL(attention__DOT__head_index)));
        }
        const unsigned first_byte = accept_bytes(bytes);
        std::cout << "PASS autonomous BOS 4096 calibrated logits and " << bytes.size() << " Wishbone bytes"
                  << " clear_clocks=" << embed_clock - story_start
                  << " embed_to_logits=" << last_logit - embed_clock
                  << " embed_to_first_byte=" << first_byte - embed_clock
                  << " cold_to_last_byte=" << cycle - story_start
                  << " ROM_reads=" << rom_reads << " SRAM_accesses=" << sram_accesses << std::endl;
        // Independent byte oracle. Only the single START above was written over
        // Wishbone. All subsequent inputs are selected by the simulated RTL.
        if (story.size() < bytes.size() || limit < bytes.size() || limit > story.size() ||
            !std::equal(bytes.begin(), bytes.end(), story.begin()))
            throw std::runtime_error("Invalid prefix length or inconsistent reference");
        std::cout << "RTL bytes: " << rendered << std::flush;
        unsigned last_progress = cycle;
        while (rendered.size() < limit) {
            if (dut.generation_error || cycle - last_progress > 12000000)
                throw std::runtime_error("Timeout or generation error during feedback");
            // Poll the FIFO periodically so sampling can run at its own pace.
            for (unsigned i=0; i<128; ++i) step();
            const auto status = wishbone(wb_status, false);
            if (!(status & 8)) continue;
            const auto actual = wishbone(wb_output, false);
            if (!(actual & 0x100) || uint8_t(actual) != story[rendered.size()])
                throw std::runtime_error("Story byte mismatch at " + std::to_string(rendered.size()));
            rendered.push_back(char(actual & 255));
            std::cout << rendered.back() << std::flush;
            last_progress = cycle;
        }
        std::cout << "\nPASS " << limit << " output bytes matched the archived software story" << std::endl;
    }

private:
    Dut dut;
    const std::vector<uint8_t>& image;
    std::string rendered;
    unsigned cycle = 0, rom_reads = 0, sram_accesses = 0;
    void edge() {
        dut.wb_clk_i = 1;
        dut.eval();
        dut.wb_clk_i = 0;
        dut.eval();
    }

    uint32_t sram_word(unsigned address) const {
        return dut.rootp->w14_caravel_core_sram_fixture__DOT__memory[address];
    }

    void count_sram_access(unsigned address) {
        for (unsigned slot = 0; slot < 4; ++slot)
            if (dut.bank_start[slot] || dut.bank_eval[slot] || dut.bank_read[slot])
                throw std::runtime_error("SRAM activation overlaps a ROM read");
        ++sram_accesses;
    }

    void step() {
        const auto& sram = *dut.rootp;
        if (sram.w14_caravel_core_sram_fixture__DOT__mem_req_valid &&
            sram.w14_caravel_core_sram_fixture__DOT__mem_req_ready)
            count_sram_access(sram.w14_caravel_core_sram_fixture__DOT__mem_req_address);
        std::array<uint32_t, 4> starts;
        for (size_t slot = 0; slot < starts.size(); ++slot) starts[slot] = dut.bank_start[slot];
        edge();
        for (unsigned slot = 0; slot < starts.size(); ++slot) {
            for (uint32_t bits = starts[slot]; bits; bits &= bits - 1) {
                const unsigned bank = slot * 32 + __builtin_ctz(bits);
                const unsigned shift = 12 * bank;
                const unsigned low = dut.bank_address[shift / 32] >> (shift % 32);
                const unsigned high = shift % 32 > 20 ? dut.bank_address[shift / 32 + 1] << (32 - shift % 32) : 0;
                const unsigned address = (low | high) & 0xfff;
                dut.bank_dout[bank] = word(image, bank * 4096 + address);
                ++rom_reads;
            }
        }
        dut.eval();
        ++cycle;
    }

    unsigned accept_bytes(const std::vector<uint8_t>& bytes) {
        size_t output = 0;
        unsigned first_byte = 0;
        const unsigned deadline = cycle + 20000;
        while (output < bytes.size() && cycle < deadline) {
            if (!(wishbone(wb_status, false) & 8)) continue;
            const auto actual = wishbone(wb_output, false);
            if (!(actual & 0x100) || uint8_t(actual) != bytes[output])
                throw std::runtime_error("Wrong text byte at position " + std::to_string(output));
            rendered.push_back(char(actual & 255));
            if (!output) first_byte = cycle;
            ++output;
        }
        if (output != bytes.size()) throw std::runtime_error("Token renderer timed out");
        return first_byte;
    }

    uint32_t wishbone(unsigned address, bool write, unsigned data = 0) {
        dut.wbs_adr_i = address;
        dut.wbs_dat_i = data;
        dut.wbs_cyc_i = dut.wbs_stb_i = 1;
        dut.wbs_we_i = write;
        for (unsigned tries = 0; tries < 4; ++tries) {
            dut.eval();
            if (dut.wbs_ack_o) {
                const uint32_t value = dut.wbs_dat_o;
                step();
                dut.wbs_cyc_i = dut.wbs_stb_i = 0;
                step();
                return value;
            }
            step();
        }
        throw std::runtime_error("Wishbone handshake timeout");
    }
};
}  // namespace

int main(int argc, char** argv) {
    if (argc != 7) return 2;
    try {
        VerilatedContext context;
        context.commandArgs(argc, argv);
        const auto image = read_file(argv[1]);
        Bench bench(context, image);
        bench.run(read_file(argv[2]), read_file(argv[3]), read_file(argv[4]), read_file(argv[5]),
                  std::stoul(argv[6]));
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
