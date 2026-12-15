#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <random>
#include "Vw13_mac_engine.h"
#include "verilated.h"

static void tick(Vw13_mac_engine* dut) {
    dut->clk = 0; dut->eval();
    dut->clk = 1; dut->eval();
}

static int64_t rshift_round_ref(int64_t x, int sh) {
    if (sh <= 0) return x << (-sh);
    return (x + (1LL << (sh - 1))) >> sh;
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto* dut = new Vw13_mac_engine();
    dut->rst_n = 0;
    dut->clear_acc = 0;
    dut->en = 0;
    dut->mode_int8 = 0;
    dut->scale_en = 0;
    dut->scale_lane_sel = 0;
    dut->scale_mantissa = 0;
    dut->scale_shift = 0;
    for (int i = 0; i < 4; i++) tick(dut);
    dut->rst_n = 1;
    tick(dut);

    std::mt19937 rng(42);
    int total_checks = 0;
    int mismatches = 0;

    // Test 128 randomized 8-lane x 40-burst (320-wide) INT4 matvecs + mantissa/shift dequant
    for (int trial = 0; trial < 128; trial++) {
        dut->clear_acc = 1;
        dut->en = 0;
        tick(dut);
        dut->clear_acc = 0;

        int64_t ref_acc[8] = {0,0,0,0,0,0,0,0};
        for (int b = 0; b < 40; b++) {
            uint64_t act_pack = 0;
            int8_t a[8];
            for (int k = 0; k < 8; k++) {
                a[k] = (int8_t)((int)(rng() % 255) - 127);
                act_pack |= ((uint64_t)(uint8_t)a[k]) << (8 * k);
            }
            dut->act_vec = act_pack;
            for (int lane = 0; lane < 8; lane++) {
                uint32_t wword = 0;
                for (int k = 0; k < 8; k++) {
                    int w4 = (int)(rng() % 15) - 7; // [-7..+7]
                    wword |= ((uint32_t)(w4 & 0xF)) << (4 * k);
                    ref_acc[lane] += (int64_t)w4 * (int64_t)a[k];
                }
                dut->rom_words[lane] = wword;
            }
            dut->mode_int8 = 0;
            dut->en = 1;
            tick(dut);
        }
        // Flush 1 pipeline stage
        dut->en = 0;
        tick(dut);

        // Verify all 8 lanes' mantissa+shift Q20.11 scaled output to 0-LSB!
        for (int lane = 0; lane < 8; lane++) {
            uint16_t sm = (uint16_t)(rng() % 32768);
            uint8_t sh = (uint8_t)(rng() % 20);
            dut->scale_en = 1;
            dut->scale_lane_sel = lane;
            dut->scale_mantissa = sm;
            dut->scale_shift = sh;
            tick(dut);
            dut->scale_en = 0;

            int32_t got = (int32_t)dut->scaled_q11_out;
            int32_t exp = (int32_t)rshift_round_ref(ref_acc[lane] * (int64_t)sm, (int)sh);
            total_checks++;
            if (got != exp) {
                std::fprintf(stderr, "MISMATCH trial=%d lane=%d acc=%lld sm=%u sh=%u got=%d exp=%d\n",
                             trial, lane, (long long)ref_acc[lane], sm, sh, got, exp);
                mismatches++;
            }
        }
    }

    std::printf("BIT-EXACT MAC + MANTISSA/SHIFT VERIFICATION: %d / %d checks passed (mismatches = %d)\n",
                total_checks - mismatches, total_checks, mismatches);
    delete dut;
    return mismatches ? 1 : 0;
}
