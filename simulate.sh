#!/usr/bin/env bash
# Build outside the checkout so a synthetic test cannot replace trained images.
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-quick}
if (( $# )); then shift; fi
case "$mode" in
  w14) exec bash w14/replay.sh "$@" ;;
  fabrics) exec python3 -B sim/check_fabrics.py "$@" ;;
  quick|all|story|tiled-story|uart-story) ;;
  *) echo "Usage: bash simulate.sh [quick|all|fabrics|story|tiled-story|uart-story|w14]" >&2; exit 2 ;;
esac
root="$PWD"
work=$(mktemp -d "${TMPDIR:-/tmp}/story-lab.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/arty" "$work/f2"
cp fpga/arty/*.{v,sv,cpp,py,sh} "$work/arty/"
cp fpga/f2/*.{v,cpp,sh} "$work/f2/"
python3 -B check.py
if [[ $mode == story || $mode == tiled-story || $mode == uart-story ]]; then
    # Import the reference next to the original scripts, put only generated
    # ROMs and simulators under the temporary working directory.
    export W13_MODEL_ROOT="$root/weights/w13"
    python3 -B sim/pack_w13.py "$work/banks"
    recorder="$root/fpga/sim/record_story.py"
    if [[ $mode == tiled-story ]]; then
        recorder="$root/sim/tiled_story.py"
        bash sim/build_fabrics.sh "$work/live" >"$work/build.log" 2>&1 \
            || { tail -40 "$work/build.log" >&2; exit 1; }
        cd "$work/live"
        exe=./Vlive_fabrics
    else
        python3 -B fpga/arty/export.py --out "$work/arty/build"
        if [[ $mode == uart-story ]]; then
            bash "$work/arty/check_uart.sh"
            exe=obj_dir/Varty_top
        else
            bash "$work/f2/check_ocl.sh"
            exe=obj_ocl/Vvocab_ocl
        fi
        cd "$work/arty/build"
    fi
    if ! python3 -Bu "$recorder" --sim "$exe" --out run.json "$@" 2>"$work/driver.log"; then
        tail -20 "$work/driver.log" >&2
        exit 1
    fi
    if (( $# == 0 )); then
        python3 -B - "$root/fpga/evidence/story.json" <<'PY'
import json, sys
from pathlib import Path
actual, expected = (json.loads(Path(p).read_text()) for p in ('run.json', sys.argv[1]))
for key in ('story', 'tokens', 'eos', 'requests', 'score_sha256', 'decisions'):
    if actual[key] != expected[key]:
        raise SystemExit(f'Run differs from archive in {key}')
print('PASS story, all sampled decisions and full score digest match the original run')
PY
    fi
    exit 0
fi
python3 -B "$work/arty/probe.py" --fixture --seed "${SEED:-92817}"
bash "$work/arty/check_uart.sh"
python3 -B "$work/arty/test_weight_change.py" "$work/arty/build/obj_dir/Varty_top"
bash "$work/f2/check_ocl.sh"
if [[ $mode == all ]]; then
    python3 -B physical/study.py
    bash rtl/check_arithmetic.sh
    bash check_w13.sh
    python3 -B sim/check_fabrics.py
    bash w14/check.sh
    bash "$work/arty/check_pmod.sh"
    bash fpga/ddr3/check.sh
    bash w14/replay.sh 4
    bash simulate.sh story
    bash simulate.sh tiled-story
fi
