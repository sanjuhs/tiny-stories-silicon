#include "Vw14_int8_head_dot.h"
#include "verilated.h"

#include <algorithm>
#include <cstdint>
#include <random>
#include <utility>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using Codes = std::vector<int8_t>;
constexpr unsigned lanes = 16;
using Wide = __int128;

struct Row {
    uint32_t scale;
    Codes weights;
};

struct Vector {
    uint32_t peak;
    Codes activation;
};

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// Generate every coefficient in memory. Keep all original matrix dimensions.
std::vector<Row> matrix(std::mt19937& rng, unsigned rows, unsigned columns) {
    std::vector<Row> result;
    for (unsigned row = 0; row < rows; ++row) {
        Row r{uint32_t(1 + rng() % 65535), Codes(columns)};
        for (auto& w : r.weights) w = int8_t(int(rng() & 255) - 128);
        result.push_back(std::move(r));
    }
    return result;
}

Wide round_ratio(Wide value, uint32_t divisor) {
    const Wide magnitude = value < 0 ? -value : value;
    const Wide quotient = magnitude / divisor;
    const Wide remainder = magnitude % divisor;
    const Wide rounded = quotient + (2 * remainder > divisor || (2 * remainder == divisor && (quotient & 1)));
    return value < 0 ? -rounded : rounded;
}

Vector quantize(const std::vector<int32_t>& input) {
    Vector vector{0, {}};
    for (const int64_t value : input) {
        const uint32_t magnitude = uint32_t(value < 0 ? -value : value);
        vector.peak = std::max(vector.peak, magnitude);
    }
    for (const auto value : input)
        vector.activation.push_back(int8_t(round_ratio(Wide(value) * 127, std::max(vector.peak, 1u))));
    return vector;
}

struct Projection { int32_t value; bool saturated; };

Projection expected(const Row& row, const Vector& vector) {
    require(row.weights.size() == vector.activation.size(), "fixture column count mismatch");
    int32_t dot = 0;
    for (unsigned col = 0; col < row.weights.size(); ++col)
        dot += int32_t(row.weights[col]) * vector.activation[col];
    const Wide reconstructed = round_ratio(Wide(dot) * vector.peak, 127);
    const Wide weighted = round_ratio(reconstructed * row.scale, 1u << 24);
    if (weighted < INT32_MIN) return {INT32_MIN, true};
    if (weighted > INT32_MAX) return {INT32_MAX, true};
    return {int32_t(weighted), false};
}

void tick(Vw14_int8_head_dot& dut) {
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
}

void reset(Vw14_int8_head_dot& dut) {
    dut.reset = 1;
    dut.operand_valid = 0;
    dut.operand_last = 0;
    dut.result_ready = 0;
    tick(dut);
    dut.reset = 0;
    tick(dut);
    require(!dut.result_valid, "stale output across reset");
}

void present(Vw14_int8_head_dot& dut, const Row& row, const Vector& vector, unsigned column) {
    dut.operand_valid = 1;
    dut.operand_last = column + lanes == row.weights.size();
    dut.row_scale_q24 = dut.operand_last ? row.scale : 0xaa07f5;
    dut.peak_q16 = dut.operand_last ? vector.peak : 0x8905;
    for (unsigned word = 0; word < lanes / 4; ++word) {
        uint32_t activation = 0, weight = 0;
        for (unsigned byte = 0; byte < 4; ++byte) {
            const unsigned index = column + word * 4 + byte;
            activation |= uint32_t(uint8_t(vector.activation[index])) << (8 * byte);
            weight |= uint32_t(uint8_t(row.weights[index])) << (8 * byte);
        }
        dut.activation[word] = activation;
        dut.weight[word] = weight;
    }
}

struct Run {
    std::vector<int32_t> results;
    unsigned cycles = 0, beats = 0, blocked_results = 0;
};

Run replay(Vw14_int8_head_dot& dut, const std::vector<Row>& matrix, const Vector& vector, bool stalls) {
    std::vector<Projection> oracle;
    for (const Row& row : matrix) oracle.push_back(expected(row, vector));
    unsigned row = 0, column = 0;
    bool showing = false;
    Run run;
    while (run.results.size() != matrix.size()) {
        ++run.cycles;
        require(run.cycles < 120000, "matrix replay timeout");
        if (!showing && row < matrix.size() && (!stalls || run.cycles % 11 != 0)) showing = true;
        dut.operand_valid = showing;
        if (showing) present(dut, matrix[row], vector, column);
        dut.result_ready = !stalls || run.cycles % 107 >= 30;
        dut.eval();
        if (dut.result_valid) {
            const auto answer = oracle[run.results.size()];
            require(dut.result_q16 == uint32_t(answer.value), "incorrect signed Q16 projection");
            require(bool(dut.saturated) == answer.saturated, "incorrect saturation flag");
            if (dut.result_ready) run.results.push_back(answer.value);
            else ++run.blocked_results;
        }
        if (dut.operand_valid && dut.operand_ready) {
            ++run.beats;
            column += lanes;
            if (column == matrix[row].weights.size()) { ++row; column = 0; }
            showing = false;
        }
        tick(dut);
    }
    require(row == matrix.size(), "fewer input rows than results");
    dut.operand_valid = 0;
    return run;
}

void test_boundaries(Vw14_int8_head_dot& dut) {
    const std::vector<Row> extremes{{0xffffff, Codes(256, -128)}, {0xffffff, Codes(256, 127)},
                                    {0, Codes(256, 127)}, {0x800000, Codes(256, -57)}};
    const Vector extreme = quantize(std::vector<int32_t>(256, INT32_MIN));
    reset(dut);
    replay(dut, extremes, extreme, true);
    const Vector tie{127, {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}};
    std::vector<Row> ties;
    for (const int8_t weight : {1, -1, 3, -3}) {
        Row row{0x800000, Codes(16, 0)};
        row.weights[0] = weight;
        ties.push_back(std::move(row));
    }
    replay(dut, ties, tie, true);
    for (const unsigned offset : {0, 6, 16, 26, 40}) {
        reset(dut);
        present(dut, ties[0], tie, 0);
        tick(dut);
        dut.operand_valid = 0;
        for (unsigned delay = 0; delay < offset; ++delay) tick(dut);
        reset(dut);
        for (unsigned delay = 0; delay < 55; ++delay) {
            require(!dut.result_valid, "interrupted row survived reset");
            tick(dut);
        }
    }
    std::cout << "boundary_and_reset_cases=13 passed\n";
}
} // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    try {
        std::mt19937 random(14);
        const auto rank = matrix(random, 128, 256);
        const auto vocab = matrix(random, 4096, 128);
        std::vector<int32_t> hidden(256);
        for (unsigned i = 0; i < hidden.size(); ++i)
            hidden[i] = int32_t((i * 52127u + 17u) % 185601u) - 92800;
        Vw14_int8_head_dot dut;
        test_boundaries(dut);
        for (const bool stalled : {false, true}) {
            reset(dut);
            const auto rank_run = replay(dut, rank, quantize(hidden), stalled);
            const auto vocab_run = replay(dut, vocab, quantize(rank_run.results), stalled);
            require(rank_run.beats + vocab_run.beats == 34816, "unexpected count of accepted arithmetic beats");
            require(!stalled || vocab_run.blocked_results != 0, "result stall was never exercised");
            std::cout << "PASS synthetic INT8 rows=4224 stalled=" << stalled << " rank_clocks=" << rank_run.cycles
                      << " vocabulary_clocks=" << vocab_run.cycles << " product_beats=34816"
                      << " total_clocks=" << rank_run.cycles + vocab_run.cycles
                      << " blocked_results=" << vocab_run.blocked_results << '\n';
        }
        dut.final();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
