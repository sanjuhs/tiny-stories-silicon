# TinyStories Silicon · The W13 storyteller

I gave W13 the prompt *“Once upon a time, there was a little robot named Chip.”* The model continued with a fragment, “ Ch”, then another, “ip”. Each choice came from a list of 4,096 integer scores computed by simulated hardware.

> Chip was not a normal robot, but he was very good at finding things. He had a big, shiny toy car that he loved to play with.

[Read the complete output](fpga/evidence/chip.md) · [Download the interactive replay](https://raw.githubusercontent.com/sanjuhs/tiny-stories-silicon/main/fpga/evidence/replay.html) · [Inspect the recorded decisions](fpga/evidence/story.json)

**This run used W13 `w13_L1x3_headB`.** It has 320 channels, 20 heads, eight passes through shared recurrent weights and a 4,096-token vocabulary. The host ran the recurrent model. Verilator ran the final vocabulary projection. The Arty A7-100T is a target for this design. No physical board, AWS FPGA instance or fabricated chip generated this story.

```mermaid
flowchart LR
    A["Host · token and state"] --> B["Eight RWKV passes"]
    B -->|"128 signed bytes + shift"| C["RTL · 4,096 × 128 INT4 weights"]
    C -->|"4,096 scores"| D["Host · top-8 sampling"]
    D -->|"next token"| A
```

## Run a simulation

The quick check needs Python 3.10+, Bash, Icarus Verilog, Verilator 5 with timing support, Make and a C++20 compiler. It works offline in a clean source archive. No model download is required.

```sh
bash simulate.sh
```

Change the inputs with `SEED=42 bash simulate.sh`. The script builds in a temporary directory, checks every score over UART and AXI4-Lite, changes a weight, checks the predicted difference and restores the original result. With Yosys installed, **`bash simulate.sh all`** also runs W13 and W14 controller tests, equivalence checks, SPI, I²C and a separate DDR3L memory diagnostic.

The [FPGA guide](fpga/README.md) includes a runnable multi-token feedback loop with synthetic parameters. The trained checkpoint and tokenizer are excluded. The replay shows recorded results, and its speed is chosen for reading.

## Where to read the RTL

| Design question | Start here | What the tests establish |
|---|---|---|
| How does the W13 controller schedule memory? | [Wishbone wrapper](rtl/user_project_wrapper.v) → [shared controller](rtl/w13_inference_core.vh) → [three fabrics](W13.md) | Control flow, reset, memory selection and FIFO behavior with test memories |
| How does a small MAC describe parallel hardware? | [Eight lanes](rtl/w13_mac_engine.v) → [signed dot product](rtl/w13_dot.vh) and [vector unit](rtl/w13_vector_wkv.v) | Equivalence with the initial public RTL, 20,000 compared cycles and 1,024 scaled arithmetic checks |
| Which block actually scored the Chip story? | [W13 integer host](fpga/model/w13_int_ref.py) → [UART and packet parser](fpga/arty/story_packet.v) → [vocabulary head](fpga/arty/vocab_head.v) | All 770,048 returned scores matched the software reference in each recorded story run |
| Where are the other interfaces? | [SPI](fpga/arty/spi.md), [I²C](fpga/arty/i2c.md), [DDR3L](fpga/ddr3/), [F2 custom logic](fpga/f2/) | Pin-level simulations, a behavioral memory test and local register transactions. Hardware remains unverified. |
| Where is the larger autonomous design? | [W14 core](w14/rtl/w14_caravel_core.sv), [RTL](w14/rtl/) and [test guide](w14/) | A separate revision with synthetic tests and external memory ports. W14 did not generate the Chip example. |

A small source file can describe many gates. The W13 ASIC MAC generates eight lanes, each operating on eight INT4 weights or four INT8 weights. That describes **64 INT4 products** per enabled input across the lanes. The FPGA demonstration uses a separate sequential engine to reduce resource use. See the [hardware map](rtl/README.md) for pipeline timing.

## What the numbers mean

The recorded Chip run used seed 11, top-eight sampling and temperature 0.85. It produced 173 continuation tokens and then stopped. Each of the 188 requests returned 4,096 signed scores. The UART and AXI4-Lite drivers exercised the same scoring circuit. They provide two interface checks and share the same numerical implementation.

The FPGA head holds 262,144 bytes of packed weights and 8,192 bytes of row scales. The full W13 packing experiment used **1,147,668 of 1,179,648 bytes** across 72 banks of 16 KiB. The small head fits an initial Artix-7 resource estimate. The complete W13 implementation still needs a tested memory path, a complete hardware recurrent datapath and physical timing closure.

## Earlier experiments · Can a storyteller fit in 10 mm²?

The **Lily** sample below came from an earlier 2-bit RWKV software experiment with a 2,048-token vocabulary. Its storage estimates, the later attention-model comparison and the abstract placement study describe separate designs. Keep those numbers separate from the W13 results above.

I gave a small RWKV model the prompt **“Once upon a time, a little girl named Lily”**. Here is part of its software continuation.

> went to the park with her mommy. They saw a big tree with a hole in it. Lily wanted to catch it, but she was too big to fly.

[Read the unedited sample](bakeoff/results/stage1/fewstate_rwkv_2bit_v2048_copy/sample_story.txt). The rhythm survives better than the plot. Can we improve the story while keeping the weights, working memory and compute on a 3.162 mm square SKY130A die?

The figure shows the later placement experiment using abstract memory footprints.

![Placement of 62 ROM banks and six SRAM banks using abstract memory footprints](figures/die.png)

### 1 · Count the bits

The [RWKV budget](bakeoff/results/stage1/fewstate_rwkv_2bit_v2048_copy/budget.json) estimates 3.44M parameters, a learned 2-bit trunk and 12.8 KiB of active memory. Multiplying the rounded parameter count by 16 gives a 55.04 Mbit FP16 reference. The [budget calculation](bakeoff/budget.py) includes vocabulary storage, encoding costs and a 3% allowance. The result is **9.25 Mbit**, about one sixth of the reference. This is an estimate before bank rounding, not a measured binary size. At 128 Kib per bank that requires 71 banks.

![FP16 compared with the estimated compressed RWKV storage](figures/compression.png)

The [early comparison](bakeoff/results/summary.json) also covers mixed precision, vector quantization, low-rank adapters and shared weights. The [sampler](bakeoff/data_utils.py) uses top-8 sampling at temperature 0.85. Expect different text on reruns.

### 2 · Spend the extra memory

A later TinyStoriesV2-GPT4 experiment used a common [5,000-story validation slice](custom/results/runpod_a100/meta_v2_full_2048.json). Lower bits per UTF-8 byte (BPB) means better prediction. These scores belong to the attention models. The early RWKV run used a different evaluation setup.

| Model | Parameters | ROM estimate | Working memory | Best quantized BPB |
|---|---:|---:|---:|---:|
| [GQA, 128 context](custom/results/runpod_a100/gqa7L_d256_swiglu640_3bit_g64/) | 4.73M | 15.86 Mbit | 21.5 KiB | 0.520089 |
| [YOCO, 512 context](custom/results/runpod_a100/yoco7L_ctx512_d256_swiglu640_3bit_g64/) | 4.72M | 15.81 Mbit | 23.81 KiB | 0.522395 |

The longer context costs an extra 2.31 KiB. Both round up to six 4 KiB banks. That makes the extra context interesting even though its validation score is slightly worse.

### 3 · Check the geometry

The [floorplan](custom/results/floorplan_sky130/floorplan_verified.json) budgets 62 × 256 Kib ROM and 6 × 4 KiB SRAM. The [OpenROAD run](custom/results/floorplan_sky130/openroad.log) uses abstract memory blocks and representative compute logic. Placement alone cannot establish timing, routability, memory functionality or full inference.

## Reproduce the checks

Run `python3 check.py` from the root with Python 3.10+ to verify the W13 recording structure, storage ratio, recorded minima and rectangle geometry offline. Run `python3 figures.py` with Matplotlib to regenerate both figures.

For new training runs, use a CUDA environment with PyTorch 2.x, NumPy, datasets, tokenizers and huggingface_hub. The scripts fetch [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) separately. These commands train models and can use substantial GPU time.

```sh
(cd bakeoff && python run_all_colab.py)
(
  cd custom || exit 1
  python train_sub04_runpod.py --work-dir work --arms teacher
  python train_gqa3bit_runpod.py --work-dir work
  python train_yoco512_runpod.py --work-dir work
)
```

For the placement study, install Yosys and OpenROAD on PATH with SKY130A at `/foss/pdks/sky130A`, then run `python3 custom/verify_floorplan_sky130.py /tmp/story-layout`.

## Release scope

This research snapshot includes training code, selected measurements, generated samples, layout scripts and RTL components. It excludes checkpoints, datasets, vendor memory libraries, process files and the full integration environment. See [sources and rights](SOURCES.md).
