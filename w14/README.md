# W14 story inference core

Start at [w14_caravel_core.sv](rtl/w14_caravel_core.sv). This is a separate six-pass, 256-channel experiment. It boots from a trained ROM image and runs the embedding, recurrent attention, feed-forward layers, head, sampler and text renderer in RTL. The C++ bench models ROM reads, drives Wishbone and checks outputs. It supplies no predicted tokens or feature vectors.

## Reproduce the trained prefix

From the repository root run `bash simulate.sh w14`. Use `bash simulate.sh w14 4` for just the first token. The script verifies [the fixtures](fixtures/w14-1024/SHA256SUMS), compiles the design, clears state and starts from token zero.

```text
RTL bytes: Once upon a time,
PASS 17 output bytes matched the archived software story
```

For the first token, [the bench](tests/replay.cpp) compares six 256-channel residual vectors and all 4,096 calibrated scores to the saved software reference. The final byte of `Once` arrived after **2,743,532 simulated clocks** from cold start. Subsequent checks compare rendered bytes with [the saved software prefix](fixtures/w14-1024/software-seed-1.txt). We checked 17 bytes in this release. Longer outputs, later internal scores and end-of-story behavior remain unverified.

The [step-1,024 fixtures](fixtures/w14-1024/) contain a packed 99-bank memory image called `physical.bin`, intermediate vectors, output scores and software text. Here “physical” refers to bank order. The file contains model data. [The behavioral SRAM wrapper](rtl/w14_caravel_core_sram_fixture.sv) supplies seven banks without a PDK.

## Run the tests

Run these commands from this directory with Bash, Verilator, Make and a C++17 compiler with `__int128` support. Tested with Verilator 5.050. Builds use a temporary directory and two parallel jobs by default. Set `JOBS` to change the parallelism. All test inputs are local.

```sh
bash check.sh          # all six tests
bash check.sh core     # top-level smoke test only
bash check.sh units    # five unit tests only
verilator --lint-only --assert --top-module w14_caravel_core rtl/*.sv
```

| Test | What it checks |
| --- | --- |
| [Core](tests/core.cpp) | Reads reset registers, writes selected seed bytes and injects a state-memory fault. After reset, checks all 5,446 full-word clears in address order with stalls and waits for the first ROM launch. The test stops before returning any trained data. |
| [Activation quantizer](tests/w14_activation_quantize_stream_tb.cpp) | Checks 960 synthetic FFN bytes with and without stalls, plus 12,117 boundary and randomized cases. |
| [Packed recurrent rows](tests/w14_wkv_old_packed_rows_tb.cpp) | Checks Q5 and Q6 unpacking with binary16 subnormals, ties to even, clipping, bad scales and invalid spans. |
| [INT8 head](tests/w14_int8_head_dot_tb.cpp) | Checks 13 boundary and reset cases, then 128 projection rows and all 4,096 vocabulary rows against an independent integer reference, with and without stalls. |
| [Shared projection](tests/w14_shared_projection_stall_tb.sv) | Checks a stalled scaler transfer, 19 exact results and reset recovery with a paired INT4 input. |
| [Recurrent commands](tests/w14_x32_recurrent_commands_tb.sv) | Checks four matrix addressing modes, a peak limit and both implementations of ROM abort and drain. |

## Trace a token

1. [Wishbone registers](rtl/tinystories_caravel_wb.sv) accept control, seed and prompt writes. The [story controller](rtl/w14_caravel_story_control.sv) and [token sequencer](rtl/w8_token_sequence.sv) coordinate state initialization and token processing.
2. The [datapath](rtl/w14_caravel_datapath.sv) shares memory and arithmetic resources with the [attention pass](rtl/w14_attention_pass.sv). The [packed-row reader](rtl/w14_wkv_old_packed_rows.sv) restores quantized recurrent state.
3. The [FFN and head datapath](rtl/w14_ffn_head_datapath.sv) uses a [shared projection](rtl/w14_int8_shared_projection.sv) for the 256 → 128 → 4,096 head. Its [accumulator](rtl/w14_int8_head_dot.sv) accepts 16 INT8 products per beat for the rank projection. The default integrated design can also take 16 extra INT4 weights per vocabulary beat. The standalone dot-product test exercises the unpaired path. A [top-eight sampler](rtl/w8_top8_sampler.sv) selects a token and the [text renderer](rtl/token_text.sv) produces output bytes.

The external memory interfaces expose 99 ROM banks of 4,096 × 32 bits each and a 13-bit word address with a 32-bit write mask for state and scratch SRAM. The original design allocated seven 1,024 × 32 SRAM banks. The tests use portable memories. Vendor macro files, the physical layout and board adapters are outside this directory.

## Which results belong to which build?

This directory includes 114 SystemVerilog files, including earlier `w8_` blocks reused in W14. The [calibration table](rtl/w14_frozen_q2_table.sv) supplies the trained per-token gains and biases. The [FFN map](rtl/w14_frozen_ffn_map.sv) describes the six passes. The [trit decoder](rtl/trit_decode.sv) restores five ternary digits per packed code.

The [archived replay and placement results](https://sanjayprasadhs.com/research/w14-replay-and-placement.txt) used an earlier RTL revision with the same checkpoint step. That version emitted `Once` in 4,640,400 clocks. The current simulation uses the later saved RTL and its cycle count is reported above. Earlier placement exceeded the available logic area. Neither clock count establishes a routed frequency or measured board speed.
