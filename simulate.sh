#!/usr/bin/env bash
# Quick run uses a fresh synthetic fixture. No checkpoint, Git history or cloud required.
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-quick}" in quick|all) ;; *) echo 'Usage: bash simulate.sh [quick|all]' >&2; exit 2 ;; esac
work=$(mktemp -d "${TMPDIR:-/tmp}/story-lab.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/arty" "$work/f2"
cp fpga/arty/*.{v,sv,cpp,py,sh} "$work/arty/"
cp fpga/f2/*.{v,cpp,sh} "$work/f2/"
python3 -B check.py
python3 -B "$work/arty/probe.py" --fixture --seed "${SEED:-92817}"
bash "$work/arty/check_uart.sh"
python3 -B "$work/arty/test_weight_change.py" "$work/arty/build/obj_dir/Varty_top"
bash "$work/f2/check_ocl.sh"
if [[ "${1:-quick}" == all ]]; then
    bash rtl/check_arithmetic.sh
    bash check_w13.sh
    bash w14/check.sh
    bash "$work/arty/check_pmod.sh"
    bash fpga/ddr3/check.sh
fi
