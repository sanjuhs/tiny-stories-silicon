#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/build"
iverilog -g2012 -s tb_uart -o check_uart ../uart.v ../tb_uart.sv
vvp check_uart
verilator --binary --timing -j 2 --top-module tb_timeout --Mdir obj_timeout \
  ../uart.v ../vocab_head.v ../story_packet.v ../arty_top.v ../tb_timeout.sv >timeout-compile.log 2>&1 \
  || { cat timeout-compile.log >&2; exit 1; }
./obj_timeout/Vtb_timeout
verilator --cc --exe --build -j 2 --top-module arty_top --Mdir obj_dir \
  ../uart.v ../vocab_head.v ../story_packet.v ../arty_top.v "$PWD/../sim_uart.cpp" >compile.log 2>&1 \
  || { cat compile.log >&2; exit 1; }
python3 -B ../probe.py --sim ./obj_dir/Varty_top
