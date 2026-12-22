# W13 F2 known-answer probe

[host_probe.c](host_probe.c) tests **one vocabulary projection** using the [OCL register map](README.md#register-map). The offline test runs the same C code against local RTL. The hardware version expects a matching FPGA image already loaded on an exclusively held slot. It never provisions an instance, loads or clears an image, or resets the FPGA.

## Run the offline test

From this directory, point `AWS_FPGA_REPO` at a local [AWS FPGA F2 checkout](https://github.com/aws/aws-fpga/tree/f2) containing both `sdk/userspace/include` and the HDK sources used by [check_hdk.sh](check_hdk.sh). The test needs Bash, Verilator, Make and C/C++ compilers. No AWS credentials, management library or hardware are needed.

```sh
export AWS_FPGA_REPO=/path/to/aws-fpga
# Only in a fresh copy without an existing ../arty/build fixture
python3 -B ../arty/probe.py --fixture
bash check_sdk.sh
```

If you already have matching `weights.hex`, `scales.hex`, `bos-input.bin` and `bos-scores.bin` in `../arty/build`, skip fixture generation. The script reads those files and removes its temporary build directory on exit.

[check_sdk.sh](check_sdk.sh) compiles the C probe against SDK headers and links [sim_sdk.cpp](sim_sdk.cpp) in place of the hardware library. Register transactions run through the [AXI driver](sim_ocl.cpp) and Verilated `cl_w13`. Seven cases check an unloaded slot, wrong ID, interrupted upload, busy device, failed write, early LAST and a corrupted score. The final projection runs without resetting after the mismatch. Both runs must consume all 4,096 scores. The final two lines should report a full match and successful recovery.

## Build

From this directory, set `SDK_DIR` to the `sdk` subdirectory of a local [AWS FPGA checkout](https://github.com/aws/aws-fpga/tree/f2/sdk). This header and object check works offline without access to a card.

```sh
cc -std=c11 -O2 -Wall -Wextra -Werror -I"$SDK_DIR/userspace/include" \
   -c host_probe.c -o /tmp/w13-host-probe.o
```

On the target Linux host with the FPGA management library installed, compile and link locally.

```sh
cc -std=c11 -O2 -Wall -Wextra -Werror -I"$SDK_DIR/userspace/include" \
   host_probe.c -L"$SDK_DIR/userspace/lib/so" -lfpga_mgmt -pthread -o host_probe
```

## Hardware run

Use only on an authorized F2 instance with the correct image and slot. The following example accesses application BAR0 of slot 0. Supply the two files paired with the ROMs used in that image. Either the synthetic Arty fixture or the trained export produces these filenames.

```sh
./host_probe 0 ../arty/build/bos-input.bin ../arty/build/bos-scores.bin
```

The input contains one shift byte from 0 to 31 and 128 raw signed activation bytes. The reference contains 4,096 little-endian 32-bit scores. The probe checks the image status, ID `0x57313346` and idle state before writing. It verifies that the input buffer fills on byte 128, starts once and consumes each valid score exactly once. LAST must coincide with row 4,095. A numerical mismatch still drains the response. Success requires all scores to agree and the device to return to idle.

An interrupted prior upload can appear idle because the register map exposes only the full flag. The probe detects an early full flag and stops before launch. If a run stops mid-transfer, restore a known reset state before retrying. Polling has a ten-second projection deadline. This cannot interrupt a stalled kernel or SDK call.

## Local evidence

The C source compiled with AWS FPGA 2.4.1 headers at `c0671419`. The offline test matched all 4,096 scores with both the archived beginning-of-sequence vector and the synthetic Arty fixture. Separate development checks rejected malformed files and confirmed the ten-second timeout. Neither the physical PCIe path nor FPGA deployment has been tested.
