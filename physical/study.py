"""Check W13 study records and reconstruct the ROM placement diagram."""
import argparse
from collections import Counter
import csv
from itertools import product
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
DESIGNS = ("baseline", "tiled", "v2")
PERIODS = (100.0, 66.667, 50.0, 33.333)
CORNERS = ("FF_n40C_1v95", "TT_25C_1v80", "SS_100C_1v60")


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def table(name):
    return list(csv.DictReader((HERE / name).read_text().splitlines()))


def summarize(slots):
    route = table("routing.csv")
    timing = table("timing.csv")
    keys = [(r["design"], r["process"], r["rc"], float(r["period_ns"])) for r in timing]
    expected = product(DESIGNS, CORNERS, ("min", "nom", "max"), PERIODS)
    check(Counter(keys) == Counter(expected), "Incomplete or duplicate timing point")
    check([row["design"] for row in route] == list(DESIGNS), "Unexpected route set")
    for row in route:
        design = row["design"]
        poses = [s for s in slots if s["design"] == design]
        for kind in ("rom", "sram"):
            n = sum(s["kind"] == kind for s in poses)
            check(n == int(row[kind + "_count"]), f"{design} {kind} count")
        origins = {(int(s["x_nm"]), int(s["y_nm"])) for s in poses}
        check(len(origins) == len(poses), "Duplicate origin")
        for x, y in origins:
            check(40000 <= x < 2880000 and 40000 <= y < 3480000, "Origin outside core")
            check(x % 460 == y % 2720 == 0, "Off-grid origin")
        total = int(row["wire_um"])
        layers = sum(int(row[f"met{i}_um"]) for i in range(1, 6))
        check(abs(layers - total) <= 5, "Layer totals disagree beyond rounding")
        print(f"{design:8}  {len(poses)} slots   {total/1e6:.6f} m   {row['route_drc']} router violations")
        for period in PERIODS:
            group = [r for r in timing if r["design"] == design and float(r["period_ns"]) == period]
            setup = [float(r["setup_slack_ns"]) for r in group]
            hold = [float(r["hold_slack_ns"]) for r in group]
            print(f"  {period:7.3f} ns  setup {sum(x>=0 for x in setup)}/9  "
                  f"hold {sum(x>=0 for x in hold)}/9  worst setup {min(setup):+.2f} ns")
        changes = {k: 100 * (int(row[k]) / int(route[0][k]) - 1)
                   for k in ("openroad_area_um2", "wire_um", "met4_um")}
        print("  Changes from baseline", *(f"{k} {v:+.2f}%" for k, v in changes.items()))


def diagram(slots):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 576" width="820" height="576">',
           '<title>W13 nominal ROM footprints and SRAM origins</title>',
           '<rect width="820" height="576" fill="#f6f7f4"/>',
           '<g font-family="Arial, sans-serif" fill="#182c37">',
           '<text x="40" y="41" font-size="24" font-weight="bold">Same wrapper, different memory grids</text>',
           '<text x="40" y="67" font-size="15">2,920 × 3,520 µm   ·   Teal blocks show ROM footprints. Orange dots mark SRAM origins.</text>']
    for x, name, title, width, height in [(45, "baseline", "Baseline and tiled", 220, 295),
                                         (465, "v2", "V2 interleaved", 240, 464.8)]:
        svg.append(f'<text x="{x}" y="111" font-size="19" font-weight="bold">{title}</text>')
        svg.append(f'<g transform="translate({x} 510) scale(.106 -.106)">')
        svg.append('<rect width="2920" height="3520" fill="#e1ebe9" stroke="#48616a" stroke-width="10"/>')
        for slot in slots:
            if slot["design"] != name:
                continue
            sx, sy = (int(slot[k + "_nm"]) / 1000 for k in ("x", "y"))
            if slot["kind"] == "rom":
                svg.append(f'<rect x="{sx}" y="{sy}" width="{width}" height="{height}" fill="#126c72"/>')
            else:
                svg.append(f'<circle cx="{sx}" cy="{sy}" r="40" fill="#da681b"/>')
        svg.append('</g>')
        label = "36 × 256 Kib" if name == "v2" else "72 × 128 Kib"
        svg.append(f'<text x="{x}" y="544" font-size="17">{label} ROM  ·  3 SRAMs</text>')
    return "\n".join(svg + ["</g></svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate the SVG")
    args = parser.parse_args()
    records = subprocess.check_output(["tclsh", "floorplan.tcl"], cwd=HERE, text=True)
    slots = list(csv.DictReader(records.splitlines()))
    summarize(slots)
    figure = HERE / "floorplans.svg"
    if args.write:
        figure.write_text(diagram(slots))
    check(figure.read_text() == diagram(slots), "Stale floorplan diagram")
    print("PASS 189 placement origins and 108 timing records")
