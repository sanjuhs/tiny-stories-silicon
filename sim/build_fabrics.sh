#!/usr/bin/env bash
# Run from the checkout root. The executable reads ROMs in its runtime cwd.
set -euo pipefail
out=${1:?Usage: bash sim/build_fabrics.sh OUTPUT_DIRECTORY}
mkdir -p "$out"
src=$(cd "$(dirname "$0")" && pwd)
verilator --cc --exe --build -j "${JOBS:-2}" --Mdir "$out" --top-module live_fabrics \
    -Irtl -DW13_MATRIX_TEST "$src/live_fabrics.sv" "$src/live_fabrics.cpp" \
    sim/memory.v rtl/baseline/w13_rom_fabric.v rtl/w13_mac_engine.v \
    rtl/tiled/w13_tiled_rom_mac_fabric.v \
    rtl/v2/w13_v2_pingpong_fabric.v rtl/v2/w13_v2_mac_engine.v
