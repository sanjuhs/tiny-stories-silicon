#!/usr/bin/env bash
# Compile against the SDK headers, link only the local Verilator test double.
set -euo pipefail
repo=$(cd "${AWS_FPGA_REPO:?Set AWS_FPGA_REPO to a local aws/aws-fpga F2 checkout}" && pwd)
shell="$repo/hdk/common/shell_stable/design"
ids="$repo/hdk/cl/examples/CL_TEMPLATE/design"
sdk="$repo/sdk/userspace/include"
cd "$(dirname "$0")"
src="$PWD"
cd ../arty/build
for f in weights.hex scales.hex bos-input.bin bos-scores.bin; do
    test -s "$f" || { echo "Missing fixture file $f" >&2; exit 1; }
done
work=$(mktemp -d "${TMPDIR:-/tmp}/w13-sdk.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
cc -std=c11 -O2 -Wall -Wextra -Werror -I"$sdk" -Dmain=w13_probe_main \
    -c "$src/host_probe.c" -o "$work/host_probe.o"
verilator --cc --exe --build -j 2 --top-module cl_w13 --Mdir "$work/obj" \
    "$src/hdk.vlt" -CFLAGS "-DW13_HDK -I$sdk" -I"$shell/interfaces" -I"$ids" \
    "$shell/sh_ddr/sh_ddr.stub.sv" ../vocab_head.v "$src/vocab_ocl.v" \
    "$src/cl_w13.sv" "$src/sim_sdk.cpp" "$work/host_probe.o" >"$work/build.log" 2>&1 \
    || { tail -40 "$work/build.log" >&2; exit 1; }
# Expected error cases print diagnostics. Show them if an assertion fails.
"$work/obj/Vcl_w13" 0 bos-input.bin bos-scores.bin 2>"$work/test.log" \
    || { cat "$work/test.log" >&2; exit 1; }
