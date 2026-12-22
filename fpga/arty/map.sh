#!/usr/bin/env bash
# 7-series resource estimates only. No timing or bitstream.
set -euo pipefail
cd "$(dirname "$0")/build"
test -s weights.hex && test -s scales.hex || { echo 'Missing exported ROMs' >&2; exit 1; }
case "${1:-uart}" in
  uart) top=arty_top; src="../uart.v ../arty_top.v"; log=map ;;
  spi|i2c) top="arty_$1"; src="../spi_link.v ../i2c_link.v ../arty_pmod.v"; log="map-$1" ;;
  *) echo 'Usage: bash map.sh [uart|spi|i2c]' >&2; exit 1 ;;
esac
yosys -ql "$log.log" -p "read_verilog ../vocab_head.v ../story_packet.v $src; synth_xilinx -family xc7 -top $top; check -assert; stat" 2>"$log-warnings.log" \
    || { tail -30 "$log.log" >&2; exit 1; }
tail -36 "$log.log"
