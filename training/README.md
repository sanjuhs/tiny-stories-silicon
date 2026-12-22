# Training the W13 storyteller

The model starts with a single block trained across eight passes. W12 makes all passes share one recurrent state. W13 freezes that trunk and trains a separate output projection while keeping the vocabulary table tied. [stages.json](stages.json) records the five runs that led to `w13_L1x3_headB`.

This is a focused extraction of the research code. It preserves the trained path, with a new stage runner, NPZ checkpoints, a short PyTorch recurrence and a standalone scorer. Other experiments, launch scripts, third-party kernels, raw text and intermediate checkpoints are excluded. The [released final tensors](../weights/w13/model.npz) and [original tokenizer](../weights/w13/data_raw/tokenizer.json) are enough for the offline check.

## Try it on CPU

Run from this directory in a Python environment with PyTorch, NumPy and Hugging Face Tokenizers. The CPU check passed with Python 3.12, torch 2.15.0, numpy 2.5.5 and tokenizers 0.23.3. The original GPU environment was only partially recorded.

```sh
python -m pip install torch numpy tokenizers
python check.py
```

[check.py](check.py) verifies the tokenizer hash, UTF-8 round trips, 221 tensors and 2,030,848 parameters. It compares 20,480 logits from a single sequence against five stateful calls for the start token followed by “Once upon a time”. The most likely first token is `Once`. It then runs two optimizer steps per stage with invented inputs and full-size layers, reloads the temporary checkpoints and verifies that head B leaves the trunk untouched.

## Score the released weights

Obtain `TinyStoriesV2-GPT4-valid.txt` from the [TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories/tree/main) and place it under `raw/`. The archived validation file has SHA-256 `6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d`.

```sh
python score.py raw/TinyStoriesV2-GPT4-valid.txt
python score.py raw/TinyStoriesV2-GPT4-valid.txt --device cuda --skip 10000 --stories 5000
```

The first command scores one story at zero-based index 10,000. The local CPU check gave **0.52263638 bits per UTF-8 byte** over 749 bytes and 192 targets. The second command is the full benchmark. The archived W13 `dx2` run measured **0.51323754 bits per byte** over 3,952,130 bytes and 991,224 targets. The benchmark uses stories 10,000 through 14,999. Each starts with zero state and token 0. Every story token contributes to the loss. The final separator is excluded. The same validation set was reused across experiments.

[score.py](score.py) applies the trained model's simulated quantization with FP32 arithmetic. This differs from a fixed-point RTL replay. The W13 configuration keeps all 4,096 vocabulary row scales in FP32 and rounds the other stored scales to FP16. The first pass's value vector is quantized to eight bits. The score uses the model probabilities directly, before sampling.

## Retrain from scratch

Full training uses a CUDA GPU with BF16 support. The archived runs used an H100 with 80 GB. The W8 parallel path imports Flash Linear Attention. Its two packages were recorded at 0.6.0. Install a compatible CUDA build of PyTorch and the additional packages in an isolated environment. These commands launch large jobs and expect enough host memory to hold the full text and token arrays.

Obtain `TinyStoriesV2-GPT4-train.txt` from the same dataset and place it beside the validation file. Start with a fresh `work/` directory.

```sh
python -m pip install einops flash-linear-attention==0.6.0 fla-core==0.6.0
python prepare.py --src raw --out work/data
python train.py w8
python train.py w12a
python train.py w12b
python train.py w12c
python train.py w13
python score.py raw/TinyStoriesV2-GPT4-valid.txt --model work/w13.npz --device cuda --stories 5000
```

Each stage reads the previous stage's selected weights and creates its own NPZ in `work/`. Run each command in a new process to reset the seed and optimizer. `--no-compile` disables torch.compile. It does not remove the W8 CUDA kernel dependency.

| Stage | Batch × targets per update | Updates | Target presentations | Archived checkpoint step |
| --- | ---: | ---: | ---: | ---: |
| W8 L1 | 64 × 512 | 61,035 | 1,999,994,880 | 61,000 |
| W12a | 512 × 128 | 610 | 39,976,960 | 610 |
| W12b | 512 × 128 | 610 | 39,976,960 | 606 |
| W12c | 512 × 128 | 1,220 | 79,953,920 | 1,220 |
| W13 P3 | 256 × 256 | 610 | 39,976,960 | 610 |

[prepare.py](prepare.py) splits on `<|endoftext|>`, strips whitespace at story boundaries, drops empty entries, and prefixes each encoded story with ID 0. The saved counts are 2,717,495 training stories and 27,630 validation stories, or 552,486,778 and 5,577,859 tokens respectively. The optional `--retrain-tokenizer` path shows the historical byte-level BPE recipe with 400,000 sampled training stories and seed 0. Newly learned vocabularies can change the ID mapping. The W13 trainer therefore requires the released tokenizer.

[train.py](train.py) selects trunk checkpoints by loss per byte on the first 50,000 targets of the archived development span starting at validation token 757,437. A data rebuild changed the span's exclusive end by one token. The release restores the archived end of 807,571. The selection window ends before either boundary. Each evaluation scores the second half of overlapping 256-token windows. The archived step numbers above describe the original selections. A new run selects its own best checkpoints.

- **W8** trains a 320-channel block with twenty 16-channel heads, eight sets of vectors and gains, a 1,280-channel feed-forward layer, INT4 row weights and rank-128 tied embeddings. Each pass keeps its own state. The parallel CUDA path uses a log-decay lower bound of −0.62.
- **W12** shares one matrix state and two shift vectors across passes. The matrix is clipped to ±256, then quantized per head. Matrix and shift writes use eight bits. Four 128-token windows carry state across a 512-token stream, with gradients detached between windows. Restarting seed 0 replays windows across stages. The table counts presentations, including repeats.
- **W13** compares three heads trained on identical batches. [heads.py](heads.py) reproduces their losses and exports the historical choice B, a separately trained rank-128 projection and final layer norm, merged with the original W12c shadow weights. In the archived BF16-trunk screen on development stories 6,000 through 6,999, A scored 0.52009, B 0.51516 and C 0.51527 bits per byte. The runner fixes the historical choice and omits the separate head-selection evaluation. The later extended head experiment did not supply the published weights.

## Provenance and limits

The starting sources were the local looped RWKV experiment's model, raw-text preprocessing, trainer, P3 head comparison, head-B exporter and raw benchmark scorer. The release retains the corresponding model operations and narrows the code to the selected configuration. Only the W8 CUDA path calls an external kernel. [wkv.py](wkv.py) implements the state equation in ordinary PyTorch for the recurrent path. Matrix storage is value by key. The [RWKV-7 reference project](https://github.com/BlinkDL/RWKV-LM) informed the architecture and initialization. [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention) provides the optional external CUDA implementation.

The training text comes from Ronen Eldan and Yuanzhi Li's [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). Consult the dataset card and each dependency's own terms before use or redistribution. This folder grants no rights over external data or libraries.

During packaging, the reduced model matched all 4,096 CPU logits at each of five input positions for the archived W8 L1, W12c and W13 checkpoints. Gradients agreed within PyTorch's comparison tolerances on that input. The original W12c and P3 artifacts merged into all 221 released tensors exactly. The public CPU check uses the final weights and synthetic training inputs. The full preprocessing job, GPU training, compiled CUDA paths and 5,000-story benchmark were **not rerun for this release**. Kernel versions, hardware and arithmetic can affect results. Exact regeneration of the archived tensors from random initialization is unverified.
