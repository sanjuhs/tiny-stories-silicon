#!/usr/bin/env bash
# All tests are synthetic and build outside the checkout.
set -euo pipefail
cd "$(dirname "$0")"
build=$(mktemp -d "${TMPDIR:-/tmp}/story-w14.XXXXXXXX")
trap 'rm -rf "$build"' EXIT

run() {
    local top=$1
    shift
    echo "Checking $top"
    if ! verilator --assert -j "${JOBS:-2}" --top-module "$top" --Mdir "$build/$top" \
        --timescale 1ns/1ps -CFLAGS "-std=c++17" "$@" rtl/*.sv >"$build/log" 2>&1; then
        tail -40 "$build/log" >&2
        exit 1
    fi
    "$build/$top/V$top"
}

case "${1:-all}" in
    all|core)
        run w14_caravel_core --cc --exe --build "$PWD/tests/core.cpp"
        [[ ${1:-all} == core ]] && exit 0 ;;
    units) ;;
    *) echo "usage: bash check.sh [core|units|all]" >&2; exit 2 ;;
esac
for top in w14_activation_quantize_stream w14_wkv_old_packed_rows w14_int8_head_dot; do
    run "$top" --cc --exe --build "$PWD/tests/${top}_tb.cpp"
done
for top in w14_shared_projection_stall_tb w14_x32_recurrent_commands_tb; do
    run "$top" --binary --timing "tests/$top.sv"
done
