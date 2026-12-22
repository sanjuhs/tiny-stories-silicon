# Trained W13 matrix tests

Run from the repository root with Python 3.9 or later and Icarus Verilog (`iverilog` and `vvp`). The script uses the Python standard library and builds in a temporary directory.

```sh
python3 sim/check_fabrics.py
```

The [driver](check_fabrics.py) checks the SHA-256 of [rom.bin](../weights/w13/rom.bin), unpacks the 17 matrices in its [manifest](../weights/w13/manifest.json) and computes an integer reference for every row. The [testbench](tb_fabrics.sv) drives all three implementations together, comparing each 24-bit accumulator and each rounded 32-bit result. It allows one extra cycle for the V2 scaler.

| Matrices | Rows per design | Input |
|---|---:|---|
| 14 shared INT4 block matrices | 4,352 | One deterministic signed vector per matrix |
| INT8 embedding and output projections | 256 | One deterministic signed vector per matrix |
| INT4 vocabulary projection | 4,096 | Real beginning-of-sequence (BOS) features from the integer model |

The first byte of [bos-input.hex](bos-input.hex) is a right shift. The remaining 128 bytes are signed activations. The Python reference must reproduce all 4,096 [archived BOS scores](../weights/w13/bos_logits_q11.i32) byte for byte before the RTL runs. To regenerate the feature input with the model dependencies installed, run [the FPGA exporter](../fpga/arty/export.py) and compare its `fpga/arty/build/bos-input.bin` with the decoded hex.

## How the test reads weights

The test unpacks the linear model image, restores rows of the column-major FFN value matrix and stripes groups of eight rows across the lanes. Each lane reads 31,872 weight words from selectors 0 through 7. Baseline and tiled use one bank per selector. V2 splits even and odd addresses across a pair of banks for every four selectors.

Selector 8 in V2 repeats two shared words across the eight lanes. The test uses channel zero to read the 4,096 vocabulary multipliers, including the tiled scalar tap. For the other matrices the testbench supplies the multipliers directly. The test issues one weight request every two clocks for all three variants.

The testbench supplies addresses, activations and scale controls. These temporary banks are laid out for independent matrix tests. The [Wishbone controller](../rtl/w13_inference_core.vh), recurrent updates and text generation are outside this test. See [W13 control tests](../W13.md) for the separate controller regression.

## Run the whole story through the fabrics

With the [story dependencies](../requirements.txt) and Verilator installed, run `bash simulate.sh tiled-story` from the root. The [driver](tiled_story.py) reuses the same token loop as the FPGA demo and overrides one operation in the integer model, the dot product with a learned matrix.

1. Stripe the 14 shared block matrices, two INT8 projections and the tied vocabulary table across eight lanes. Transpose the input projection to make each output row contiguous.
2. For every matrix call, the [host driver](live_fabrics.cpp) sends a word address and signed activations to the [three circuits in parallel](live_fabrics.sv). The baseline, tiled and V2 accumulators must agree. A disagreement stops the run.
3. Compare each returned dot product to NumPy. Pass the RTL values into the next operation. The host applies scales and gains, computes normalization, nonlinearities and recurrent state updates, chooses the next token from the scores, and issues memory requests. The test bypasses the W13 ASIC controllers.
4. Compare the final scores, sampling decisions and complete story with the saved Chip run. With the default prompt each design computed **7,333,504 output rows** across **21,244 matrix calls** for 188 token inputs.

The activation port is eight bits wide. A small number of input embedding vectors exceed that range. The driver splits such vectors into two signed-byte vectors and adds the two hardware results. To exercise this case, run `bash simulate.sh tiled-story --prompt q --tokens 1`. This produces one split input. The default story required none.

### Why the two tests use different weights

Both start with the same W13 tensors. The archived [ROM packing experiment](pack_w13.py) rounds row scales to FP16 before quantizing the block and projection matrices. The [integer storyteller](../fpga/model/w13_int_ref.py) derives those coefficients with FP32 scales. Of 1,957,888 matrix coefficients, 3,720 differ by one integer unit. All 524,288 vocabulary coefficients agree. The live driver checks these counts when it creates the banks.

- `fabrics` uses the archived linear ROM and checks the hardware accumulators and scalers on independent vectors.
- `tiled-story` builds temporary banks from the storyteller’s coefficients and uses real activations from all eight passes. It checks raw hardware sums and runs the scales on the host. A matching story does not imply that the archived ROM is interchangeable.
