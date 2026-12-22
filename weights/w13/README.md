# W13 · w13_L1x3_headB

This is the model that wrote the [Chip story](../../fpga/evidence/chip.md). It is a small English research model trained on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). Its intended use is studying recurrent inference, storage and fixed-point arithmetic. It can repeat itself or lose the plot. Sampled text is model output.

One 320-channel RWKV block with 20 heads runs eight times per input token. W12 shares state across the passes. Head B adds its own output projection while reusing the vocabulary table. See [training stages and evaluation](../../training/) for the lineage, seeds and data splits.

| File | Use |
|---|---|
| [model.npz](model.npz) | All 221 tensors, 2,030,848 FP32 values. Load with NumPy and `allow_pickle=False`. The W12 trunk and head B export were checked against these arrays. |
| [tokenizer.json](data_raw/tokenizer.json) | Original byte-level BPE vocabulary of 4,096 entries. Token zero starts and ends a story. |
| [rom.bin](rom.bin) and [manifest](manifest.json) | Linear packed image and region offsets for 72 banks. Includes matrices, scales, lookup tables and vocabulary data. |
| [bos_logits_q11.i32](bos_logits_q11.i32) | 4,096 independent signed little-endian scores at the start of a sequence. |
| [SHA256SUMS](SHA256SUMS) | Checksums for the five inputs above. |

## Two storage budgets

The full ROM uses **1,147,668 bytes** of 1,179,648 available. The smaller FPGA circuit holds only the vocabulary head. Its 524,288 signed four-bit coefficients use 256 KiB, and one two-byte multiplier per row adds 8 KiB. The host provides features and retains recurrent state.

Run `python3 sim/pack_w13.py /tmp/w13-banks` from the repository root with [dependencies](../../requirements.txt) installed and a new output path. It rebuilds 72 banks and checks the bytes and region map against the archive. The [matrix tests](../../sim/FABRICS.md) reorder rows for their test harness. The published linear image alone does not turn the W13 scheduling prototype into an autonomous model.

The [Apache 2.0 license](../../LICENSE) covers these original model files. The training text is obtained separately. See [sources and rights](../../SOURCES.md).
