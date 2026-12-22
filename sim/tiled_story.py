"""Run W13's 17 weight matrices through all three ASIC ROM and MAC fabrics."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

from check_fabrics import ROOT, ROM_SHA, matrix_rows, pack, write_banks

sys.path.insert(0, str(ROOT / "fpga/sim"))
import record_story
from w13_int_ref import MODEL_ROOT, W13IntegerChipModel


def stripe(out, model):
    """Distribute each group of eight rows across the eight hardware lanes."""
    rom = (MODEL_ROOT / "rom.bin").read_bytes()
    if hashlib.sha256(rom).hexdigest() != ROM_SHA:
        raise ValueError("Unexpected W13 image")
    regions = json.loads((MODEL_ROOT / "manifest.json").read_text())["regions"]
    lanes = [[] for _ in range(8)]
    layout = {}
    changes = entries = 0
    matrices = {name: data[0] for name, data in model.blk.items()}
    matrices.update(emb=model.emb_q, emb_proj=model.emb_proj[0], out_proj=model.out_proj[0])
    for key, desc in regions.items():
        if len(desc.get("shape", [])) != 2:
            continue
        prefix, fmt = key.rsplit(".", 1)
        name = prefix.removeprefix("block.")
        bits = {"q4": 4, "q8": 8}[fmt]
        # The archival packing experiment rounds row scales to FP16 before
        # quantization. The Chip story uses the integer host’s FP32 scales.
        packed = np.array(list(matrix_rows(rom, desc, bits)), dtype=np.int32)
        matrix = matrices[name]
        delta = np.abs(matrix - packed)
        if delta.max() > 1 or (name == "emb" and delta.any()):
            raise ValueError(f"{name} does not match the expected quantization pair")
        changes += np.count_nonzero(delta)
        entries += delta.size
        # Token embeddings use a row vector times the projection. Store
        # its transpose so the MACs always operate on consecutive rows.
        if name == "emb_proj":
            matrix = matrix.T
        layout[name] = (len(lanes[0]), bits, matrix)
        for i, row in enumerate(matrix):
            lanes[i % 8].extend(pack(row.tolist(), bits, 32))
    if len(layout) != 17 or any(len(words) != 31872 for words in lanes):
        raise ValueError("Unexpected W13 matrix layout")
    if (changes, entries) != (3720, 1957888):
        raise ValueError("Unexpected differences from packed model")
    print(f"Story vs packed ROM: {changes:,}/{entries:,} coefficients differ by one unit")
    # This driver requests raw accumulators. The host applies row scales.
    write_banks(out, lanes, [])
    return layout


class FabricModel(W13IntegerChipModel):
    def __init__(self):
        super().__init__()
        self.process = None
        self.layout = stripe(Path.cwd(), self)
        self.used = set()
        self.calls = self.rows = self.splits = 0

    def query(self, offset, rows, bits, vector):
        header = struct.pack("<4I", offset, rows, vector.size, bits)
        self.process.stdin.write(header + vector.astype(np.int8).tobytes())
        self.process.stdin.flush()
        reply = self.process.stdout.read(4 * rows)
        if len(reply) != 4 * rows:
            raise RuntimeError("Incomplete reply from the fabric simulator")
        self.calls += 1
        self.rows += rows
        return np.frombuffer(reply, dtype="<i4").astype(np.int64)

    def dot(self, name, weights, vector):
        offset, bits, matrix = self.layout[name]
        if name not in self.used:
            np.testing.assert_array_equal(matrix, weights, err_msg=name)
            self.used.add(name)
        # A few embedding activations exceed the signed byte range.
        # Linearity permits two exact dot products without clipping.
        first = np.clip(vector, -128, 127)
        raw = self.query(offset, len(matrix), bits, first)
        if not np.array_equal(vector, first):
            rest = vector.astype(np.int64) - first
            if rest.min() < -128 or rest.max() > 127:
                raise OverflowError("Activation exceeds two signed bytes")
            raw += self.query(offset, len(matrix), bits, rest)
            self.splits += 1
        expected = super().dot(name, weights, vector)
        if not np.array_equal(raw, expected):
            row = int(np.flatnonzero(raw != expected)[0])
            raise ValueError(f"{name} row {row} RTL {raw[row]} expected {expected[row]}")
        return raw


def main():
    args = record_story.arguments(__doc__)
    # Create the ROMs before Verilator initializes its memory models.
    model = FabricModel()
    with subprocess.Popen([args.sim.resolve()], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as process:
        model.process = process
        record_story.generate(args, model, model.score_features)
        process.stdin.close()
        if process.wait(timeout=10):
            raise RuntimeError("Fabric simulator failed")
        if model.used != set(model.layout):
            raise ValueError("Some W13 matrices were never used")
        print(f"PASS all three fabrics, {len(model.used)} matrices, {model.calls:,} requests, "
              f"{model.rows:,} rows per design, {model.splits} split inputs")


if __name__ == "__main__":
    main()
