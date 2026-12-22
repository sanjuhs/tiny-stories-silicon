# W13 physical design studies

V2 reduced total routed wire by **35.63%** and reported design area by **14.69%** relative to baseline. All three SKY130A studies used the same 2,920 × 3,520 µm wrapper, so the die outline stayed fixed. None met setup at every tested corner at 10 MHz.

![W13 memory grids reconstructed from the placement scripts](floorplans.svg)

## What changed

The [baseline](../rtl/baseline) routes eight 32-bit ROM words to a central MAC. The [tiled variant](../rtl/tiled) places a MAC in each channel's RTL hierarchy and assigns its nine banks to one row when names permit. The placer chooses the logic locations. This cut met4 wire by 4.43%, while total routed wire grew by 1.53%.

[V2](../rtl/v2) alternates banks by address parity. It also changes both memory abstracts, row spacing and the placement halo. These changes occurred together. This experiment cannot isolate how much each change contributed. Both memory grids have a nominal capacity of 294,912 32-bit ROM words and 12 KiB of SRAM. Capacity alone does not establish addressability or full inference.

## What the tools reported

| Metric | Baseline | Tiled | V2 |
|---|---:|---:|---:|
| Yosys mapped cell area, µm² | 154,460.64 | 154,172.86 | 154,994.90 |
| OpenROAD design area, mm² | 5.281595 | 5.281084 | 4.505523 |
| Total routed wire, m | 2.592102 | 2.631758 | 1.668478 |
| met4 wire, mm | 163.557 | 156.304 | 31.714 |
| Vias | 194,164 | 194,489 | 177,673 |
| Detailed router violations | 0 | 1 | 0 |
| Final antenna nets / pins flagged | 61 / 61 | 65 / 69 | 14 / 14 |
| Setup corners passing at 100 ns | 7/9 | 4/9 | 7/9 |
| Hold corners passing at 100 ns | 9/9 | 9/9 | 9/9 |
| Typical process, nominal RC setup slack at 100 ns | +49.73 ns | +41.50 ns | +53.77 ns |
| Worst setup slack at 100 ns | −60.98 ns | −107.36 ns | −45.75 ns |

[Routing data](routing.csv) comes from Yosys and the last detailed routing, area, antenna and power summaries in each OpenROAD placement and routing run. The separately rounded layer lengths can differ from the router total by a few micrometres. Antenna counts refer to the last net and pin checks, which differ from some earlier summary counts.

[Timing data](timing.csv) contains 108 archived OpenSTA results from three designs, three process corners, three extraction cases and four clock periods. Each row includes worst setup slack, worst hold slack and total negative setup slack in nanoseconds. The process labels encode temperature and voltage. The [timing procedure](timing.tcl) uses 0.50 ns setup and 0.25 ns hold uncertainty with 6 ns I/O delays.

## Limits

The tiled router reported a met1 short to ground. All three runs retained antenna violations. The baseline power-grid analysis failed connectivity checks on both rails (PSM-0069). All three power reports warned that register activity propagation failed to converge after 50 passes (STA-2402). Treat the power column as diagnostic only. These results do not establish foundry signoff, fabricated performance, power savings or a sustained story rate.

## Reproduce the comparison

From the repository root, use Python 3 and Tcl 8.5 or newer.

```sh
python3 physical/study.py
tclsh physical/floorplan.tcl
python3 physical/study.py --write
```

The first command checks the timing grid, layer sums, placement counts and diagram, then prints the comparison. The second emits nominal macro origins in nanometres. The third regenerates the SVG. The [placement script](floorplan.tcl) preserves the grid, site snapping and strip selection logic. The diagram shows planned positions, without routed wires or memory internals.

The archive contains numeric extracts and adapted study procedures. A new physical implementation would require the appropriate memory and process views, linked netlists and parasitics. Those inputs are outside this archive. For functional coverage, see the [trained matrix tests](../sim/FABRICS.md).

## Memory reference

For a planned chipIgnite implementation, the reference is ChipFoundry’s [CF_SRAM_1024x32 LEF and notice](https://github.com/chipfoundry/CF_SRAM_1024x32/blob/b722e3dce8696fb75e9e532a27169e0ea836ed5b/lef/CF_SRAM_1024x32.lef#L1-L22). The [official integration example](https://github.com/chipfoundry/caravel_user_sram) shows the installation steps. The simulations in this repository use [portable models](../sim/memory.v). See [sources and rights](../SOURCES.md).
