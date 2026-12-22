#!/usr/bin/env bash
# Compare the RTL under review with the original implementation in Git.
set -euo pipefail
cd "$(dirname "$0")"
base=fb0d928753d7e13a6d35643d0db0edc26c5ece4a
rtl=.
work=$(mktemp -d "${TMPDIR:-/tmp}/w13-check.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
for module in w13_mac_engine w13_vector_wkv; do
    file="$module.v"
    git show "$base:rtl/$file" > "$work/$file"
    verilator --lint-only "$rtl/$file"
    yosys -ql "$work/proof.log" -p "
        read_verilog $work/$file; rename $module gold
        read_verilog $rtl/$file; rename $module gate
        proc; opt; memory; opt; async2sync; opt_clean
        equiv_make gold gate equiv; hierarchy -top equiv
        equiv_struct; equiv_simple -seq 1; equiv_induct -seq 2
        equiv_status -assert
    " || { tail -20 "$work/proof.log"; exit 1; }
    grep 'are proven' "$work/proof.log"
    sed "s/^module $module /module old_$module /" "$work/$file" > "$work/old_$file"
done
iverilog -g2012 -s tb_compare -o "$work/test" "$work"/old_*.v \
    "$rtl/w13_mac_engine.v" "$rtl/w13_vector_wkv.v" tb_compare.sv
vvp "$work/test"
verilator --cc --exe --build -j 2 --top-module w13_mac_engine --Mdir "$work/build" \
    "$rtl/w13_mac_engine.v" "$PWD/tb_w13_bitexact.cpp" > "$work/build.log" 2>&1 \
    || { cat "$work/build.log"; exit 1; }
"$work/build/Vw13_mac_engine"
