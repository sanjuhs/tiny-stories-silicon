#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT

tiled=rtl/tiled/w13_tiled_rom_mac_fabric.v
iverilog -g2012 -Wall -Irtl -s tb_arithmetic -o "$build/math" sim/tb_arithmetic.sv \
    rtl/{w13_mac_engine,w13_vector_wkv}.v rtl/v2/w13_v2_mac_engine.v "$tiled"
vvp "$build/math"
iverilog -g2012 -Wall -Wno-sensitivity-entire-array -Irtl -DW13_TAGS -s tb_memory -o "$build/memory" sim/{memory.v,tb_memory.sv} \
    rtl/w13_sram_bridge.v rtl/baseline/w13_rom_fabric.v "$tiled" \
    rtl/v2/{w13_v2_sram_bridge,w13_v2_pingpong_fabric}.v
vvp "$build/memory"

# The three controller entry points define the same module. Build one at a time.
for variant in baseline tiled v2; do
    files=(rtl/user_project_wrapper.v rtl/w13_vector_wkv.v sim/memory.v rtl/"$variant"/*.v)
    if [[ "$variant" != v2 ]]; then files+=(rtl/w13_sram_bridge.v); fi
    if [[ "$variant" == baseline ]]; then files+=(rtl/w13_mac_engine.v); fi
    verilator --cc --exe --build -j 2 -Irtl --top-module user_project_wrapper \
        --Mdir "$build/$variant" "${files[@]}" "$PWD/sim/tb_control.cpp" \
        > "$build/compile.log" 2>&1 || { cat "$build/compile.log" >&2; exit 1; }
    "$build/$variant/Vuser_project_wrapper" "$variant"
done
