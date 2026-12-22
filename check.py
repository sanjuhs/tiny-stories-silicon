"""Check the archived numbers offline, including when Python runs with -O."""
from collections import Counter
import json
from math import ceil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "custom/results"


def check_budget():
    run = ROOT / "bakeoff/results/stage1/fewstate_rwkv_2bit_v2048_copy"
    budget = json.loads((run / "budget.json").read_text())
    if "too big to fly" not in (run / "sample_story.txt").read_text():
        raise ValueError("RWKV sample differs from the quoted story")
    banks = ceil(budget["rom_Mbit"] * 1e6 / (128 * 1024))
    ratio = 16 * budget["unique_params_M"] / budget["rom_Mbit"]
    if not (banks == budget["rom_banks"] == 71 and budget["sram_KiB"] == 12.8 and round(ratio, 2) == 5.95):
        raise ValueError("RWKV budget disagrees with the recorded bank count, SRAM or ratio")
    print("RWKV FP16 bits / estimated ROM bits", round(ratio, 2))


def check_score(run):
    folder = RESULTS / "runpod_a100" / run
    metrics = (folder / "metrics.jsonl").read_text().splitlines()
    best = min(json.loads(line)["canon_bpb_quant"] for line in metrics)
    if best != json.loads((folder / "summary.json").read_text())["best_canon_bpb"]:
        raise ValueError(f"{run} summary disagrees with the best logged score {best}")
    print(run.split("_")[0], best, "bits/byte")


def check_floorplan():
    data = json.loads((RESULTS / "floorplan_sky130/floorplan_verified.json").read_text())
    counts = Counter(m["kind"] for m in data["placements"])
    if data["openroad_exit_code"] != 0 or counts != {"rom": 62, "sram": 6}:
        raise ValueError(f"Expected a successful run with 62 ROM and 6 SRAM banks, got {counts}")
    rectangles = []
    for macro in data["placements"]:
        x, y = macro["x_um"], macro["y_um"]
        right, top = x + macro["w_um"], y + macro["h_um"]
        if not (0 <= x < right <= 3162 and 0 <= y < top <= 3162):
            raise ValueError(f"{macro['name']} outside the die or empty")
        for left, bottom, r, t, name in rectangles:
            if x < r and right > left and y < t and top > bottom:
                raise ValueError(f"{macro['name']} overlaps {name}")
        rectangles.append((x, y, right, top, macro["name"]))
    print("68 memory rectangles within die, no overlap")


if __name__ == "__main__":
    check_budget()
    check_score("gqa7L_d256_swiglu640_3bit_g64")
    check_score("yoco7L_ctx512_d256_swiglu640_3bit_g64")
    check_floorplan()
