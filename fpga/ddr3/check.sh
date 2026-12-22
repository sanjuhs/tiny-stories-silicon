#!/usr/bin/env bash
# Offline. No MIG installation or board required.
set -euo pipefail
cd "$(dirname "$0")"
work=$(mktemp -d "${TMPDIR:-/tmp}/ddr3-sweep.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
verilator --lint-only -Wall --top-module memory_sweep memory_sweep.v
yosys -q -p 'read_verilog memory_sweep.v; synth_xilinx -family xc7 -top memory_sweep; check -assert'
# Parse the board wrapper without elaborating vendor IP and clock primitives.
iverilog -g2012 -i -s arty_ddr3 -tnull memory_sweep.v arty_ddr3.v
iverilog -g2012 -s tb_sweep -Ptb_sweep.BITS=17 -o "$work/test" memory_sweep.v tb_sweep.sv
vvp "$work/test"
