"""Run the three W13 ROM/MAC fabrics on the released trained matrices."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ROM_SHA = "a358134ce2ccd0fb1597d0eb64c8161b9a516116dd9ed14771ede7c198646092"


def matrix_rows(rom, desc, bits):
    rows, cols = desc["shape"]
    start = desc["byte_offset"]
    raw = rom[start:start + rows * cols * bits // 8]
    if bits == 8:
        values = struct.unpack(f"{len(raw)}b", raw)
    else:
        # The low nibble is the first coefficient, in two's complement.
        values = [(x ^ 8) - 8 for b in raw for x in (b & 15, b >> 4)]
    for r in range(rows):
        if desc.get("layout") == "col_major":  # ffn_value
            yield values[r::rows]
        else:
            yield values[r*cols:(r+1)*cols]


def pack(values, bits, width):
    per_word = width // bits
    mask = (1 << bits) - 1
    for start in range(0, len(values), per_word):
        yield sum((v & mask) << (bits * i)
                  for i, v in enumerate(values[start:start + per_word]))


def write_banks(out, channels, head_scales):
    def bank(width, index, data):
        if len(data) > 1 << width:
            raise ValueError("ROM bank overflow")
        padded = data + [0] * ((1 << width) - len(data))
        (out / f"rom{width}_{index}.hex").write_text("".join(f"{x:08x}\n" for x in padded))

    for lane, words in enumerate(channels):
        # Baseline and tiled have 9 banks per lane. Reserve selector 8 for scalars.
        for b in range(8):
            bank(12, 9*lane+b, words[4096*b:4096*(b+1)])
        bank(12, 9*lane+8, head_scales if lane == 0 else [])
        # V2 stripes four selectors across each even/odd pair.
        for b in range(4):
            base = (b // 2) * 16384
            bank(13, 4*lane+b, words[base+b%2:base+16384:2])
    for b in range(4):
        bank(13, 32+b, head_scales[b::2] if b < 2 else [])


def prepare(out, rom_path):
    rom = rom_path.read_bytes()
    if hashlib.sha256(rom).hexdigest() != ROM_SHA:
        raise ValueError("Expected the released W13 rom.bin")
    regions = json.loads(rom_path.with_name("manifest.json").read_text())["regions"]
    matrices = [k for k, d in regions.items() if len(d.get("shape", [])) == 2]
    matrices.sort(key=lambda k: regions[k]["byte_offset"])
    bos = bytes.fromhex((ROOT / "sim/bos-input.hex").read_text())
    channels = [[] for _ in range(8)]
    vectors = []
    head_scales = []
    for i, name in enumerate(matrices):
        desc = regions[name]
        rows, cols = desc["shape"]
        base, fmt = name.rsplit(".", 1)
        bits = {"q4": 4, "q8": 8}[fmt]
        head = base == "emb"
        scales = regions[base + (".scale_f32" if head else ".scale_f16")]
        scale_fmt = "f" if head else "e"
        s = struct.unpack_from(f"<{rows}{scale_fmt}", rom, scales["byte_offset"])
        exponent = min(28, max(0, math.floor(math.log2(32767 / max(s)))))
        mant = [min(32767, round(x * (1 << exponent))) for x in s]
        if head:
            shift, *x = struct.unpack("<B128b", bos)
            head_scales = mant
        else:
            # Deterministic signed stimulus. No propagation between matrices.
            x = [((j * 73 + 19 * i + (j >> 3)) & 255) - 128 for j in range(cols)]
            shift = exponent
        beats = cols * bits // 32
        vectors.append(f"{int(bits == 8)} {rows} {beats} {shift} {int(head)}")
        vectors.extend(f"{word:016x}" for word in pack(x, 8, 64 if bits == 4 else 32))
        scores = []
        for r, row in enumerate(matrix_rows(rom, desc, bits)):
            channels[r % 8].extend(pack(row, bits, 32))
            acc = sum(a * w for a, w in zip(x, row))
            if not -(1 << 23) <= acc < 1 << 23:
                raise ValueError(f"{name} row {r} outside the signed accumulator range")
            y = (acc * mant[r] + ((1 << shift) >> 1)) >> shift
            scores.append(y)
            vectors.append(f"{mant[r]:04x} {acc & 0xffffff:06x} {y & 0xffffffff:08x}")
        if head:
            expected = rom_path.with_name("bos_logits_q11.i32").read_bytes()
            if struct.pack("<4096i", *scores) != expected:
                raise ValueError("BOS software scores differ from the archived Q11 scores")
        print(f"[{i:2}] {name:<24} {rows:4} x {cols}", flush=True)
    if len(matrices) != 17 or len(head_scales) != 4096 or any(len(c) != 31872 for c in channels):
        raise ValueError("Incomplete W13 matrix set")
    (out / "vectors.txt").write_text("\n".join(vectors) + "\n")
    write_banks(out, channels, head_scales)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rom", nargs="?", type=Path, default=ROOT / "weights/w13/rom.bin")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        out = Path(work)
        prepare(out, args.rom)
        subprocess.run([
            "iverilog", "-g2012", "-Wall", "-Wno-sensitivity-entire-array", "-Irtl",
            "-DW13_MATRIX_TEST", "-s", "tb_fabrics", "-o", out / "test",
            "sim/memory.v", "sim/tb_fabrics.sv",
            "rtl/baseline/w13_rom_fabric.v", "rtl/w13_mac_engine.v",
            "rtl/tiled/w13_tiled_rom_mac_fabric.v",
            "rtl/v2/w13_v2_pingpong_fabric.v", "rtl/v2/w13_v2_mac_engine.v",
        ], cwd=ROOT, check=True)
        subprocess.run(["vvp", "test"], cwd=out, check=True)


if __name__ == "__main__":
    main()
