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

## Reproduce the story from a fresh clone

The [trained weights and tokenizer](weights/w13/), [training recipe](training/), [integer model](fpga/model/w13_int_ref.py) and [RTL](rtl/) are here. For the story use Python 3.12, Bash, Verilator 5, Make and a C++ compiler. Install Icarus Verilog, Tcl (`tclsh`) and Yosys for the full suite. The hardware tests ran with Verilator 5.050 and a C++20 toolchain.

```sh
git clone https://github.com/sanjuhs/tiny-stories-silicon.git
cd tiny-stories-silicon
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash simulate.sh story
```

Look for `PASS 188 requests / 770048 scores, EOS=True`. The test rebuilds all 72 ROM banks, checks the output of every vocabulary row, samples from the RTL scores and compares every decision and the story to the archive. To change the input, run `bash simulate.sh story --prompt "One day a bird found a key." --tokens 40`. With custom inputs the reference still checks every score.

## Run the story through baseline, tiled and V2 RTL

```sh
bash simulate.sh tiled-story
```

This version sends **all 17 learned weight matrices** through three ROM and MAC designs in parallel. Each computed 7,333,504 row results across 21,244 matrix calls and reproduced the Chip story. The [live testbench](sim/live_fabrics.sv) stops on disagreement. [The host](sim/tiled_story.py) checks the sums against NumPy and feeds the RTL results forward through all eight passes.

One detail matters for replication. The story uses FP32 scales when quantizing the weights. The historical 72-bank exporter rounds many of those scales to FP16 first. That changes 3,720 of 1,957,888 stored coefficients by one unit. Both versions are checked separately in [the test guide](sim/FABRICS.md).

## Choose a hardware experiment

| Command from the root | What it proves |
|---|---|
| `bash simulate.sh uart-story` | Generates the same story through the simulated Arty RX and TX pins. Slower than the default AXI4-Lite path. |
| `bash simulate.sh fabrics` | Drives [all 17 trained matrices](sim/FABRICS.md) through the baseline, tiled and V2 datapaths. Compares 8,704 rows per design. Requires Python and Icarus only. |
| `bash check_w13.sh` | Exercises the [three controllers](W13.md) with zero ROM, including reset, bank selection and Wishbone. |
| `bash simulate.sh w14` | Runs the separate [W14 trained core](w14/) from reset through 17 bytes of text. The RTL handles recurrence, sampling and feedback. |
| `bash simulate.sh quick` | Tests UART and AXI4-Lite with synthetic data, then changes a weight and checks the predicted effect. |
| `bash simulate.sh all` | Runs the quick tests, arithmetic equivalence, controllers, trained matrices, W14 units and first token, SPI, I²C, DDR3L client, the trained AXI4-Lite story and the three-fabric story. Run the full UART story and 17-byte W14 test separately. |

**Where end-to-end reproduction stops.** Both W13 runs generate text with a host. In the tiled run the host schedules memory traffic, scales sums, updates recurrent state and samples tokens. The three ASIC controllers use synthetic activations and implement only part of the projection schedule. Their trained matrix checks supply addresses and vectors from a testbench. A complete autonomous W13 ASIC run would still need the full recurrent datapath and an integrated memory schedule. W14 is the design to study for autonomous inference.

The [FPGA guide](fpga/) separates the simulated interfaces from physical board bring-up. The [physical design study](physical/) compares all three W13 floorplans. V2 reduced routed wire length by 35.63% relative to baseline. Every design still missed setup in at least two of nine timing corners at 10 MHz.

## Where to read the RTL

| Design question | Start here | What the tests establish |
|---|---|---|
| How does the W13 controller schedule memory? | [Wishbone wrapper](rtl/user_project_wrapper.v) → [shared controller](rtl/w13_inference_core.vh) → [three fabrics](W13.md) | Control flow, reset, memory selection and FIFO behavior with test memories |
| How does a small MAC describe parallel hardware? | [Eight lanes](rtl/w13_mac_engine.v) → [signed dot product](rtl/w13_dot.vh) and [vector unit](rtl/w13_vector_wkv.v) | Equivalence with the initial public RTL, 20,000 compared cycles and 1,024 scaled arithmetic checks |
| Which block actually scored the Chip story? | [W13 integer host](fpga/model/w13_int_ref.py) → [UART and packet parser](fpga/arty/story_packet.v) → [vocabulary head](fpga/arty/vocab_head.v) | All 770,048 returned scores matched the software reference in each recorded story run |
| Where are the other interfaces? | [SPI](fpga/arty/spi.md), [I²C](fpga/arty/i2c.md), [DDR3L](fpga/ddr3/), [F2 custom logic](fpga/f2/) | Pin-level simulations, a behavioral memory test and local register transactions. Hardware remains unverified. |
| Where is the larger autonomous design? | [W14 core](w14/rtl/w14_caravel_core.sv), [RTL](w14/rtl/) and [test guide](w14/) | Six first-step attention residuals, 4,096 calibrated scores and the text prefix `Once upon a time,` match the W14 software run. |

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

## Research history and license

[Chip Design](https://github.com/sanjuhs/chip-design) collects the experiments behind the storyteller, including unsuccessful candidates and their measurements. This repository is the runnable W13 release and the later W14 hardware study.

Original code, W13 weights and released model images are available under [Apache 2.0](LICENSE). Training text, process files and vendor memory views remain upstream. See [sources and rights](SOURCES.md).
