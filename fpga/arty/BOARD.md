# Test an Arty A7-100T vocabulary projection

This is the arithmetic and serial interface for the final layer of a small language model. A real model uses the same HDL. This review kit generates **synthetic test weights** and an independent Python result for all 4,096 output rows. It contains no trained weights, tokenizer or recurrent model. No story is stored in the FPGA.

## Quick start

From the **arty** directory of a fresh copy, use Python 3.10+ to generate the test files.

```sh
python3 probe.py --fixture
```

This generates the two ROM images and one known-answer test in `build/`. The generator refuses to overwrite existing files. Keep the test data and its bitstream together.

**Optional local simulation** requires Bash, Icarus Verilog, Verilator 5 with timing support, Make and a C++20 compiler. The second command uses Yosys for a resource estimate only.

```sh
bash check_uart.sh
bash map.sh
```

**Build for the board** using Vivado with Artix-7 device support on a supported PC. Use a Vivado command prompt in the extracted directory.

```sh
vivado -mode batch -source build.tcl
```

Confirm that the board has the XC7A100TCSG324-1 part. Review `build/timing.rpt`, `build/route.rpt`, `build/utilization.rpt` and `build/drc.rpt`. The script targets a 100 MHz clock and stops on a missing or negative setup or hold path result. It neither connects to hardware nor writes to flash. The Vivado flow has yet to be tested on the target board.

**Run the serial check** once the build passes. Use the board’s data-capable USB-JTAG cable. In Hardware Manager, open the target and program the FPGA with the newly built `build/arty_w13.bit` for this session. Press and release BTN0. Close other serial monitors. Use Python with pyserial on the computer connected to USB. Substitute the UART device shown by the first command.

```sh
python3 -m serial.tools.list_ports
python3 probe.py --port COM5
```

The expected result is **PASS 4096/4096 scores and frame bytes matched the local test fixture**. The first four standard LEDs indicate reset released, processing or transmitting, checksum queued, and error. Wait for the final serial stop bit before sending another request. An invalid frame sets error. Reset and retry if a request times out.

## Other connections

The [Arty A7-100T](https://digilent.com/shop/arty-a7-100t-artix-7-fpga-development-board/) already bridges USB to UART. The USB host sees a serial port, and our logic sees RX and TX. To check the client on Unix with pyserial installed, run `python3 -B check_serial.py` after `bash check_uart.sh`. The virtual port uses a standard terminal setting because macOS pseudo-terminals lack custom baud control. The simulator clocks 100 fabric cycles per bit. This test cannot check USB enumeration, the bridge chip or electrical timing.

Two separate builds use Pmod JA. Neither is active in the UART build. Use the [SPI protocol](spi.md) or [I²C protocol](i2c.md) with an external controller and a common ground. Verify 3.3 V levels and use external pull-ups for I²C. Each command below builds only the selected interface. Check the reports after each build because the report filenames are shared.

```sh
bash check_pmod.sh
vivado -mode batch -source build.tcl -tclargs spi
vivado -mode batch -source build.tcl -tclargs i2c
```

| JA pin | FPGA pin | SPI | I²C |
|---|---|---|---|
| 1 | G13 | CS_N | SCL |
| 2 | B11 | MOSI | SDA |
| 3 | A11 | MISO | unused |
| 4 | D12 | SCLK | unused |
| 7 | D13 | DATA_READY | DATA_READY |

The builds produce `arty_w13_spi.bit` and `arty_w13_i2c.bit` under `build/`. These paths still require Vivado and hardware validation. In particular, check asynchronous I/O timing on the board.

## How the test works

- [vocab_head.v](vocab_head.v) reads 16 words per vocabulary row. Each word holds eight consecutive signed INT4 weights with the first column in the low nibble. A 19-bit accumulator handles 128 signed products. The design multiplies that sum by a nonnegative row scale, adds half a step for a nonzero shift, shifts right arithmetically and returns the low 32 bits. There is no saturation.
- [arty_top.v](arty_top.v) accepts one request at a time at 1,000,000 baud, 8N1. Send hex A5 5A, a shift of 0–31, 128 signed INT8 values, and the XOR of the shift and vector bytes. The reply is hex 5A A5, 4,096 signed little-endian 32-bit scores, then the XOR of all score bytes. Wait for the entire reply before the next request.
- [sim_uart.cpp](sim_uart.cpp) drives and samples the serial pins at 100 clocks per bit. It tests rejection of a bad checksum before the first valid request. [tb_uart.sv](tb_uart.sv) checks all byte values, back-to-back frames, clock offset, reset and framing errors. [tb_timeout.sv](tb_timeout.sv) drops a checksum, sends one on the timeout boundary, then checks a different request without a reset.
- [arty100.xdc](arty100.xdc) follows the [Digilent master constraints](https://github.com/Digilent/digilent-xdc/blob/master/Arty-A7-100-Master.xdc). The FPGA receives on A9 and transmits on D10. The [board description](https://digilent.com/shop/arty-a7-100t-artix-7-fpga-development-board/) lists the device and memory.


## What boots

The PC loads the bitstream through JTAG. The FPGA configures its logic and initializes block RAM from the two ROM images embedded at build time. Reset releases after the 100 MHz clock runs and BTN0 is low. The receiver then waits silently for a valid request. There is no processor, firmware loader, operating system, flash writer or automatic story on this FPGA. The PC sends the first request.

A power cycle removes the JTAG-loaded design. The board can load a bitstream from QSPI flash if configured separately. This project has not programmed or tested flash boot, and the runtime Pmod SPI peripheral uses separate pins and logic. This procedure leaves any existing flash image untouched. See the [Digilent configuration guide](https://digilent.com/reference/programmable-logic/arty-a7/reference-manual).
