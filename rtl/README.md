# W13 hardware map

The W13 ASIC RTL lives here. The [FPGA RTL](../fpga/arty/), [AXI4-Lite wrapper](../fpga/f2/vocab_ocl.v), [autonomous W14 core and its submodules](../w14/rtl/) and [simulation memories](../sim/memory.v) have separate build targets. Run `bash simulate.sh tiled-story` from the repository root to use all three datapaths in the [live story loop](../sim/FABRICS.md#run-the-whole-story-through-the-fabrics). [Compare the floorplans](../physical/) to see the corresponding area and timing trade-offs.

Start with [the shared controller](w13_inference_core.vh). The three implementations share a Wishbone register interface and a control schedule. Each build selects one memory fabric. The MAC and vector blocks below are two parts of that design.

| Follow the signal | Files |
|---|---|
| Configuration, reset and host access | [Wrapper](user_project_wrapper.v) → [controller](w13_inference_core.vh) → [SRAM bridge](w13_sram_bridge.v) |
| Baseline | [ROM fabric](baseline/w13_rom_fabric.v) → [MAC](w13_mac_engine.v) → [dot product](w13_dot.vh) |
| Tiled | [Tiled ROM and MAC fabric](tiled/w13_tiled_rom_mac_fabric.v) |
| V2 | [Ping-pong fabric](v2/w13_v2_pingpong_fabric.v) → [V2 MAC](v2/w13_v2_mac_engine.v) |
| Recurrent vector math | [Vector unit](w13_vector_wkv.v) |
| Host-assisted FPGA story demo | [UART](../fpga/arty/arty_top.v) → [packet parser](../fpga/arty/story_packet.v) → [vocabulary head](../fpga/arty/vocab_head.v) |
| Later autonomous controller experiment | [W14 top](../w14/rtl/w14_caravel_core.sv) and [tests](../w14/README.md) |

Read the [W13 simulation notes](../W13.md) before compiling. Use one implementation at a time. The two-line entry files include the common controller. The story demo runs the final scoring layer through separate sequential RTL.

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

From the repository root, run
`bash rtl/check_arithmetic.sh`. It needs Bash, Yosys, Icarus Verilog,
Verilator, Make and a C++ compiler. Temporary build files are cleaned up.

- Yosys checks both modules against [the original sources](../sim/original) from commit `fb0d928` using normalized resets
  and sequential induction. Any unresolved equivalence point fails the run.
- The side-by-side simulation checks 20,000 cycles including resets, signed
  extremes, accumulator wrap, all eight vector operations and scale shifts.
- The original C++ reference independently checks 1,024 scaled INT4 results.

The comparisons test the existing arithmetic contract. They do not establish
full-model correctness, clock frequency, area or energy.
