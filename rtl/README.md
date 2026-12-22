# W13 arithmetic review

These are two standalone building blocks. There is no top-level inference
engine, FPGA pin assignment or vendor memory library in this directory.

## Follow one input through the MAC

1. At edge N, each lane takes a 32-bit word. In INT4 mode it pairs eight
   signed nibbles with eight signed activation bytes, least significant first.
   In INT8 mode it uses four weights and the low four activations.
2. At edge N+1, an enabled dot updates the lane's wrapping 24-bit sum.
   Clear drops both the pending dot and the current input.
3. Scale reads the sum from *before* its edge. To scale the last update,
   assert scale enable at N+2. A disabled scaler holds its previous output.
   The shared multiplier adds half a step before arithmetic right shift.
   With a zero shift the rounding offset is zero.

A useful boundary case is four pairs of −128 and −128. The sum is +65,536,
which needs 18 signed bits before extension into the accumulator.

## Follow one vector operation

The vector unit captures operands and opcode at N and writes back at N+1.
An idle cycle can drain an earlier operation. Accumulator clear acts on
writeback and does not suppress the vector result. MAC adds the full product
to the accumulator. The 16-bit result uses product bits 26 through 11. The
sigmoid, tanh and decay paths are piecewise-linear approximations.

## Check the refactor

From a Git clone with the original commit in its history, run
`bash rtl/check_arithmetic.sh`. It needs Bash, Git, Yosys, Icarus Verilog,
Verilator, Make and a C++ compiler. Temporary build files are cleaned up.

- Yosys checks both modules against commit `fb0d928` using normalized resets
  and sequential induction. Any unresolved equivalence point fails the run.
- The side-by-side simulation checks 20,000 cycles including resets, signed
  extremes, accumulator wrap, all eight vector operations and scale shifts.
- The original C++ reference independently checks 1,024 scaled INT4 results.

The comparisons test the existing arithmetic contract. They do not establish
full-model correctness, clock frequency, area or energy.
