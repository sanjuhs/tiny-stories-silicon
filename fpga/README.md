# What ran on W13

**One layer of TinyStories ran as clocked digital logic on a Mac.** Verilator compiled the Verilog into a local executable. A Python program ran the remainder of the model. No board was attached, and no bitstream or AWS FPGA image was used.

This directory contains RTL, drivers, local tests and a [recorded story replay](evidence/replay.html). The [example transcript](evidence/seed-92817.txt) comes from running the synthetic checks below. The other logs cover the trained run. Run `bash simulate.sh story` or `bash simulate.sh uart-story` from the repository root for the trained model. [Weights and tokenizer](../weights/w13/) are included. Vendor files and board images are external.

## Follow a token

1. The host processes a token through the embedding, eight recurrent passes, normalization and a projection down to 128 signed bytes. It keeps the model state.
2. For UART the host sends 132 bytes including a header, shift and checksum. The [test driver](arty/sim_uart.cpp) toggles the simulated clock, drives the RX pin for 100 clocks per bit, then samples TX in the middle of each bit. At a 100 MHz design clock this models 1 Mbaud.
3. The [packet parser](arty/story_packet.v) loads the vector and checks the checksum. The [vocabulary head](arty/vocab_head.v) reads locally exported INT4 weights and scales. It accumulates 128 products per vocabulary entry, rescales and rounds the result, then waits for the transport to take the score. The response contains 4,096 signed 32-bit scores in 16,387 bytes including framing.
4. Python checks every returned score against its integer reference, aborting on disagreement. It then samples from the **returned** scores. The RTL receives neither text nor the expected scores. The next token goes back through the same loop.

With seed 11 the 14-token prompt “Once upon a time, there was a little robot named Chip.” led to 173 more tokens, followed by an end token. Including the initial start token, the host made 188 requests. Request 15 was the first sampled decision. It selected token 1865, the fragment “ Ch”. Any video or interactive replay of this run shows recorded decisions at a chosen playback speed.

## Results with the trained head

| Path | What was measured | What remains open |
|---|---|---|
| UART pins | 188 × 4,096 exact scores, 16,519,005 simulated clocks per request. The refactored parser reproduced the prior story record and clock log byte for byte. | USB bridge, board clock, wiring and real throughput |
| SPI mode 0 | One start vector, 4,096 exact scores and framing at 5 MHz simulated SCLK | External controller and board timing |
| I²C address 0x42 | Same vector and all scores in 513 reads at 100 kHz simulated SCL | Pull-ups, external controller and physical stretch timing |
| AXI4-Lite and F2 custom logic | Each ran the same 188 requests, with 770,048 exact scores per run. A C client also passed against a local SDK test double. | Vendor shell simulation, image build, real PCIe and EC2 |
| DDR3L client | A separate AXI memory model passed two complementary 2 MiB sweeps and injected errors. | Generated memory controller, physical calibration and integration with inference |

All story runs share the same arithmetic engine. The score stream digest was `b08d27a7f9fb5978223893577b83981609950727f94621b1225e1fdeb1bf70bb` (SHA-256 of little-endian signed 32-bit values). Comparing the scores to Python tests the arithmetic. Comparing the transports checks that they preserved those scores.

## Change a weight and predict the result

The [challenge script](arty/test_weight_change.py) gives the simulator only the two ROM files in a temporary directory and a request on standard input. It calculates a prediction independently from the packed nibbles. For the trained start vector, changing the first weight in row 430 (“Once”) by one unit changed its score from **31,723 to 31,876**. The predicted and observed changes were both +153. The other 4,095 scores stayed identical. Restoring that weight restored every score. This passed through both UART and the F2 custom logic top.

## Try your own data

Run the following in the `fpga/` directory of a fresh copy. The synthetic fixture has no model dependency. Choose any integer seed. Different seeds change both the weights and inputs, so expect a different row and score. The fixture refuses to overwrite existing data. Use Bash, Python 3.10+, Icarus, Verilator 5 with timing support, Make, a C++20 compiler and Yosys for the memory test.

```sh
python3 -B arty/probe.py --fixture --seed 92817
bash arty/check_uart.sh
python3 -B arty/test_weight_change.py arty/build/obj_dir/Varty_top
bash arty/check_pmod.sh
bash ddr3/check.sh
```

With pyserial installed, `python3 -B arty/check_serial.py` runs the host serial client through a Unix pseudo-terminal to the simulated UART pins. The pseudo-terminal carries bytes without a physical baud rate. For optional F2 checks, use a local [AWS FPGA checkout](https://github.com/aws/aws-fpga/tree/c0671419010779e0ebcc136987ba2c8fd167b063) with HDK and SDK headers. These commands make no cloud requests.

```sh
export AWS_FPGA_REPO=/path/to/aws-fpga
bash f2/check_hdk.sh
bash f2/check_sdk.sh
python3 -B arty/test_weight_change.py arty/build/obj_hdk/Vcl_w13
```

## Run the recurrent host with synthetic parameters

After building the UART simulator above, run the following from `fpga/` with NumPy installed.

```sh
python3 -B sim/synthetic.py --seed 13 --steps 4
bash f2/check_ocl.sh
python3 -B sim/synthetic.py --sim arty/build/obj_ocl/Vvocab_ocl --seed 13 --steps 4
```

[The runner](sim/synthetic.py) creates fresh tensors with W13 dimensions, exports their ROMs to a temporary directory and starts at token ID zero. The [integer model](model/w13_int_ref.py) updates the state through all eight passes. The host feeds each sampled ID back into the model. Four steps check 16,384 scores. Random parameters produce IDs without meaningful text.

## Generate text with the released model

After installing [the story dependencies](../requirements.txt), run from the repository root. These commands build in fresh temporary directories and leave any local board project alone.

```sh
bash simulate.sh story
bash simulate.sh uart-story
bash simulate.sh story --prompt "One morning a robot opened a box." --tokens 32 --seed 9
```

The [exporter](arty/export.py) builds the two FPGA ROMs and checks the first vector against archived scores. [The story recorder](sim/record_story.py) verifies every score before sampling. The [decision file](evidence/story.json) contains eight candidates per decision and a digest of the full stream. The default tests compare the regenerated decisions, score digest and output with this record. To retain trained ROMs for board work, run `python3 -B arty/export.py` inside `fpga/` with an unused build directory.

## Hardware order

Start with the [UART procedure](arty/BOARD.md) on an Arty A7-100T. Check the synthetic vector through its built-in USB-to-UART bridge before attempting a trained image. [SPI](arty/spi.md) and [I²C](arty/i2c.md) are alternative builds sharing Pmod JA. The [DDR3L design](ddr3/README.md) is a separate diagnostic. **Programming that diagnostic overwrites the first 2 MiB of volatile board memory.** The local simulation only changes simulated memory. The [F2 probe](f2/host_probe.md) needs a matching image on a real instance for a hardware test.
