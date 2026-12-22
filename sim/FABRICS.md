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
