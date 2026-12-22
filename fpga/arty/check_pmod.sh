#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/build"
for bus in spi i2c; do
    iverilog -g2012 -Wall -s "tb_$bus" -o "tb_$bus" "../${bus}_link.v" "../tb_$bus.sv"
    vvp "tb_$bus"
done
python3 - <<'PY'
from functools import reduce
from operator import xor
from pathlib import Path
for stem, header, src, size in [('request','a55a','bos-input.bin',129), ('expected','5aa5','bos-scores.bin',16384)]:
    payload = Path(src).read_bytes()
    if len(payload) != size:
        raise ValueError('Bad fixture length')
    frame = bytes.fromhex(header) + payload + bytes([reduce(xor,payload)])
    Path(stem + '.hex').write_text(''.join(f'{b:02x}\n' for b in frame))
PY
verilator --binary --timing --timescale 1ns/1ns -j 2 --top-module tb_pmod --Mdir obj_pmod \
  ../vocab_head.v ../story_packet.v ../spi_link.v ../i2c_link.v ../arty_pmod.v ../tb_pmod.sv \
  >pmod-compile.log 2>&1 || { tail -20 pmod-compile.log; exit 1; }
./obj_pmod/Vtb_pmod
