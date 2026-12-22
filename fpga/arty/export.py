"""Build the two FPGA ROM images and a small offline serial test fixture."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "model"))
import w13_int_ref as ref


def export(model, out, archive=None):
    out.mkdir(exist_ok=True)
    if any((out / name).exists() for name in ("weights.hex", "scales.hex", "bos-input.bin", "bos-scores.bin")):
        raise FileExistsError("Use a fresh build directory to avoid mixing ROMs")
    q, m = model.emb_q, model.emb_sm
    if q.shape != (4096, 128) or q.min() < -8 or q.max() > 7:
        raise ValueError("Expected 4096 x 128 signed INT4 vocabulary")
    if m.shape != (4096,) or m.min() < 0 or m.max() > 32767:
        raise ValueError("Expected unsigned 15-bit row multipliers")
    # A word holds eight adjacent columns, column zero in the low nibble.
    nibbles = (q.reshape(-1, 8) & 15).astype(np.uint32)
    words = (nibbles << (4 * np.arange(8, dtype=np.uint32))).sum(axis=1, dtype=np.uint32)
    np.savetxt(out / "weights.hex", words, fmt="%08x")
    np.savetxt(out / "scales.hex", m, fmt="%04x")
    x, shift, _ = model.step_features(0, model.init_state())
    saved = model.score_features(x, shift).astype("<i4")
    if archive is not None:
        np.testing.assert_array_equal(saved, np.fromfile(archive, dtype="<i4"))
    (out / "bos-input.bin").write_bytes(bytes([shift]) + x.astype(np.int8).tobytes())
    (out / "bos-scores.bin").write_bytes(saved.tobytes())
    print(f"W13 head ready in {out}. {words.nbytes + m.size * 2:,} bytes of ROM.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "build")
    export(ref.W13IntegerChipModel(), parser.parse_args().out, ref.MODEL_ROOT / "bos_logits_q11.i32")
