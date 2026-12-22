# Can a storyteller fit in 10 mm²?

I gave a small RWKV model the prompt **“Once upon a time, a little girl named Lily”**. It continued in software:

> went to the park with her mommy. They saw a big tree with a hole in it. Lily wanted to catch it, but she was too big to fly.

[Read the unedited sample](bakeoff/results/stage1/fewstate_rwkv_2bit_v2048_copy/sample_story.txt). The rhythm survives better than the plot. Can we improve the story while keeping the weights, working memory and compute on a 3.162 mm square SKY130A die?

This is a **pre-silicon study**. The three experiments below answer different parts of that question. No fabricated chip generated this text.

![Placement of 62 ROM banks and six SRAM banks using abstract memory footprints](figures/die.png)

## Review the hardware

Start with the [MAC and vector walkthrough](rtl/README.md). Run `bash rtl/check_arithmetic.sh` in a full Git clone to compare the arithmetic blocks with the original RTL. No GPU or PDK is needed for this check.

## 1 · Count the bits

The [RWKV budget](bakeoff/results/stage1/fewstate_rwkv_2bit_v2048_copy/budget.json) estimates 3.44M parameters, a learned 2-bit trunk and 12.8 KiB of active memory. Multiplying the rounded parameter count by 16 gives a 55.04 Mbit FP16 reference. The [budget calculation](bakeoff/budget.py) includes vocabulary storage, encoding costs and a 3% allowance. The result is **9.25 Mbit**, about one sixth of the reference. This is an estimate before bank rounding, not a measured binary size. At 128 Kib per bank that requires 71 banks.

![FP16 compared with the estimated compressed RWKV storage](figures/compression.png)

The [early comparison](bakeoff/results/summary.json) also covers mixed precision, vector quantization, low-rank adapters and shared weights. The [sampler](bakeoff/data_utils.py) uses top-8 sampling at temperature 0.85. Expect different text on reruns.

## 2 · Spend the extra memory

A later TinyStoriesV2-GPT4 experiment used a common [5,000-story validation slice](custom/results/runpod_a100/meta_v2_full_2048.json). Lower bits per UTF-8 byte (BPB) means better prediction. These scores belong to the attention models. The early RWKV run used a different evaluation setup.

| Model | Parameters | ROM estimate | Working memory | Best quantized BPB |
|---|---:|---:|---:|---:|
| [GQA, 128 context](custom/results/runpod_a100/gqa7L_d256_swiglu640_3bit_g64/) | 4.73M | 15.86 Mbit | 21.5 KiB | 0.520089 |
| [YOCO, 512 context](custom/results/runpod_a100/yoco7L_ctx512_d256_swiglu640_3bit_g64/) | 4.72M | 15.81 Mbit | 23.81 KiB | 0.522395 |

The longer context costs an extra 2.31 KiB. Both round up to six 4 KiB banks. That makes the extra context interesting even though its validation score is slightly worse.

## 3 · Check the geometry and arithmetic

The [floorplan](custom/results/floorplan_sky130/floorplan_verified.json) budgets 62 × 256 Kib ROM and 6 × 4 KiB SRAM. The [OpenROAD run](custom/results/floorplan_sky130/openroad.log) uses abstract memory blocks and representative compute logic. Placement alone cannot establish timing, routability, memory functionality or full inference.

Separately, the [W13 MAC test](rtl/bitexact_parity.log) passed 1,024 arithmetic checks. The next milestone is to match all 4,096 output logits against the integer reference, then close power connectivity, antenna, DRC and LVS checks before considering fabrication.

## Reproduce the checks

Run `python3 check.py` from the root with Python 3.10+ to verify the storage ratio, recorded minima and rectangle geometry offline. Run `python3 figures.py` with Matplotlib to regenerate both figures.

For new training runs, use a CUDA environment with PyTorch 2.x, NumPy, datasets, tokenizers and huggingface_hub. The scripts fetch [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) separately. These commands train models and can use substantial GPU time.

```sh
(cd bakeoff && python run_all_colab.py)
cd custom
python train_sub04_runpod.py --work-dir work --arms teacher
python train_gqa3bit_runpod.py --work-dir work
python train_yoco512_runpod.py --work-dir work
```

For the placement study, install Yosys and OpenROAD on PATH with SKY130A at `/foss/pdks/sky130A`, then run `python3 custom/verify_floorplan_sky130.py /tmp/story-layout`. To exercise the standalone MAC with Verilator and a C++ compiler:

```sh
cd rtl
verilator --cc --exe --build -Wno-fatal --top-module w13_mac_engine w13_mac_engine.v tb_w13_bitexact.cpp
./obj_dir/Vw13_mac_engine
```

## Release scope

This research snapshot includes training code, selected measurements, generated samples, layout scripts and RTL components. It excludes checkpoints, datasets, vendor memory libraries, process files and the full integration environment. See [sources and rights](SOURCES.md).
