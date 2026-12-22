# W14 story inference core

Start at [w14_caravel_core.sv](rtl/w14_caravel_core.sv). The top connects the Wishbone interface, controller, six sequential attention and recurrent passes, feed-forward layers, vocabulary head, sampler and text output. This review copy lets you trace that hierarchy, exercise the real top through initialization and test the arithmetic with synthetic inputs. It cannot generate a trained story without the missing model, calibration and vocabulary data.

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

The external memory interfaces expose 99 ROM banks of 4,096 × 32 bits each and a 13-bit word address with a 32-bit write mask for state and scratch SRAM. The original design allocated seven 1,024 × 32 SRAM banks. The memory macros, their contents, the physical layout and board adapters are outside this directory.

## Source and limits of the evidence

This directory contains 112 SystemVerilog files from the saved W14 design. Files with a `w8_` prefix are earlier blocks reused in the live hierarchy. Of the 112 files, 110 retain the original source bytes. The [FFN map](rtl/w14_frozen_ffn_map.sv) retains six address descriptors with an updated comment. The [calibration table](rtl/w14_frozen_q2_table.sv) replaces the learned per-token values with identity calibration for every token (Q16 gain 65,536 and zero bias). The [trit decoder](rtl/trit_decode.sv) implements the arithmetic mapping from 243 packed codes to five ternary digits. The top-level smoke test and test runner were added for this release.

The [archived W14 replay and placement results](https://sanjayprasadhs.com/research/w14-replay-and-placement.txt) concern a **separate trained build** with the step-1,024 checkpoint and behavioral memories. On the beginning-of-sequence input, that simulation matched six post-attention residuals and all 4,096 logits against software. It emitted `Once` in 4,640,400 clocks from cold start through the last byte. The first three warm intervals averaged 4,628,100 clocks. Placement exceeded the available logic area. There was no routed timing result or measured board throughput for that build.

The saved RTL evolved after the archived run. The tests above establish initialization and selected arithmetic behavior for this copy only. The archived logits, sampled text and cycle counts require the trained build. The earlier 3.44-million-parameter software story demo, the 62-ROM floorplan and the W13 FPGA work are separate experiments.
