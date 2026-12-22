#!/usr/bin/env bash
# Verilate the W14 core and a seven-bank synchronous behavioral SRAM.
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -gt 1 || ! ${1-17} =~ ^[1-9][0-9]{0,2}$ ]] || (( ${1-17} < 4 || ${1-17} > 721 )); then
    echo 'Usage: bash simulate.sh w14 [number of output bytes from 4 to 721]' >&2
    exit 2
fi
fixture=fixtures/w14-1024
work=$(mktemp -d "${TMPDIR:-/tmp}/story-replay.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
top=w14_caravel_core_sram_fixture
(cd "$fixture" && if command -v sha256sum >/dev/null; then sha256sum -c SHA256SUMS; else shasum -a 256 -c SHA256SUMS; fi)
verilator --cc --exe --build -j "${JOBS:-3}" -CFLAGS '-std=c++17 -O3' \
    --assert --x-initial unique --x-assign unique --top-module "$top" \
    --Mdir "$work/build" rtl/*.sv "$PWD/tests/replay.cpp" > "$work/build.log" 2>&1 \
    || { tail -40 "$work/build.log" >&2; exit 1; }
"$work/build/V$top" "$fixture/physical.bin" "$fixture/bos-ffn-inputs.bin" \
    "$fixture/head.bin" "$fixture/bos-first-token.bin" "$fixture/software-seed-1.txt" "${1:-17}"
