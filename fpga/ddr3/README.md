# Arty A7-100T DDR3L bring-up

This standalone design checks the first 2 MiB of board memory. **Programming it starts a destructive RAM test automatically.** It overwrites addresses `0x0000000` through `0x01fffff` twice. Use a dedicated board session with no data to preserve. The scripts never program a board or write flash.

The [Digilent Rev E.0 preset](https://github.com/Digilent/vivado-boards/blob/d8d43ed9f3f7e367ee3de82782ed601d88305677/new/board_files/arty-a7-100/E.0/1.0/mig.prj) selects an XC7A100T-CSG324-1, MT41K128M16XX-15E, 256 MiB, 16 physical data lines at 1.35 V, a 3 ns memory clock and a 4:1 PHY. It supplies the DDR pins and an active-low system reset. The [board constraints](arty_ddr3.xdc) follow [Digilent’s master XDC](https://github.com/Digilent/digilent-xdc/blob/master/Arty-A7-100-Master.xdc) for the oscillator, BTN0 and LEDs.

The [board top](arty_ddr3.v) generates 166.667 MHz system and 200 MHz reference clocks from the board's 100 MHz oscillator. The [client](memory_sweep.v) runs on MIG's UI clock and waits for calibration. The [AXI4 interface](https://docs.amd.com/r/en-US/ug586_7Series_MIS/AXI4-Slave-Interface-Signals) uses 28-bit byte addresses, 128-bit data, 4-bit IDs and one aligned beat per request. Write address and data may complete independently. The client waits for each write response and checks each read's ID, response, final-beat flag and value.

## Local verification

Run from this directory with Bash, Verilator, Yosys and Icarus Verilog.

```sh
bash check.sh
```

The behavioral test passed two complete sweeps of 131,072 addresses. Each sweep writes all addresses before checking them to expose aliasing. The second complements every bit of the first pattern. The test forces channel stalls and both write handshake orders, then injects timeout, calibration loss, reset during a write, response errors, bad read ID, missing RLAST and data corruption. Verilator lint and Yosys 7-series synthesis passed for the client. Icarus only parses the board wrapper, skipping vendor modules.

Vivado and physical hardware were unavailable here. Controller generation, clocking, implementation, DDR calibration and on-board data integrity remain unverified. This test does not execute TinyStories or measure sustained bandwidth.

## Build and run

1. Confirm the board revision, part and installed memory match the preset. Use Vivado with Artix-7 support and MIG 7 Series. Stage the unchanged XML with Python 3 and curl. For offline builds, pass an existing copy as `python3 fetch_mig.py /path/to/mig.prj`. The script verifies the pinned SHA-256 before writing `build/mig.prj`.

   ```sh
   python3 fetch_mig.py
   vivado -mode batch -source build.tcl
   ```

2. The [build script](build.tcl) recreates the generated project under `build/project` and uses [AMD's XML import flow](https://docs.amd.com/r/en-US/ug586_7Series_MIS/Upgrading-the-ISE/CORE-Generator-MIG-Core-in-Vivado). Check MIG's generated ports and pin constraints, then inspect `build/{timing,route,drc,utilization}.rpt` before using the bitstream. The script stops on missing or negative setup or hold slack.
3. In Vivado Hardware Manager, program the FPGA over USB-JTAG with `build/arty_ddr3.bit` for this session. The test starts after calibration. Press and release BTN0 to reset the controller and repeat the sweep.

| Standard LED | Meaning |
|---|---|
| 0 | Board clock generator locked |
| 1 | MIG calibration completed |
| 2 | Both patterns verified with no errors |
| 3 | Sticky fault, including loss of calibration or 2²⁷ UI clocks without progress |

LED 0 alone indicates the controller has yet to report calibration. The watchdog only runs once the UI clock and UI reset permit it. A passing test covers the first 2 MiB. A model port still needs a weight loader and a buffered reader that handles variable latency.
