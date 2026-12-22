#!/usr/bin/env bash
# Run locally in a workspace with the exported W13 head ROMs.
set -euo pipefail
cd "$(dirname "$0")"
src=$PWD
cd ../arty/build
verilator --cc --exe --build -j 2 --top-module vocab_ocl --Mdir obj_ocl \
    ../vocab_head.v "$src/vocab_ocl.v" "$src/sim_ocl.cpp" >ocl-build.log 2>&1 \
    || { tail -30 ocl-build.log >&2; exit 1; }
python3 -B ../probe.py --sim obj_ocl/Vvocab_ocl
