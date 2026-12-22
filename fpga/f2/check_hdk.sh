#!/usr/bin/env bash
# Exercise our CL through the actual F2 port declarations. No shell model or AWS API.
set -euo pipefail
repo=$(cd "${AWS_FPGA_REPO:?Set AWS_FPGA_REPO to a local aws/aws-fpga F2 checkout}" && pwd)
shell="$repo/hdk/common/shell_stable/design"
ids="$repo/hdk/cl/examples/CL_TEMPLATE/design"
cd "$(dirname "$0")"
src="$PWD"
cd ../arty/build
verilator --cc --exe --build -j 2 --top-module cl_w13 --Mdir obj_hdk \
  "$src/hdk.vlt" -CFLAGS -DW13_HDK -I"$shell/interfaces" -I"$ids" \
  "$shell/sh_ddr/sh_ddr.stub.sv" ../vocab_head.v "$src/vocab_ocl.v" \
  "$src/cl_w13.sv" "$src/sim_ocl.cpp" >hdk-build.log 2>&1 \
  || { tail -40 hdk-build.log >&2; exit 1; }
python3 -B ../probe.py --sim obj_hdk/Vcl_w13
