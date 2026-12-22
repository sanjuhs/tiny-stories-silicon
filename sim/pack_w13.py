"""Rebuild all 72 W13 ROM banks in a fresh directory and check the published bytes."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tokenizers import Tokenizer

SOURCE = Path(__file__).resolve().parents[1] / "weights" / "w13"
ROM_BANK_WORDS = 4096          # 4,096 x 32-bit words = 16,384 bytes = 128 Kib per rom128_bank
NUM_ROM_BANKS = 72             # 72 x 16 KiB = 1,179,648 bytes (9.437 Mbit)
TOTAL_ROM_WORDS = NUM_ROM_BANKS * ROM_BANK_WORDS

D = 320
HEAD = 16
N_HEADS = D // HEAD            # 20
F = 1280                       # 4 * D
RANK = 128
VOCAB = 4096
PASSES = 8


def quant_per_row_int4(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row INT4 in [-7, +7] with FP16 row scales (matching lrwkv.model.int_weight)."""
    amax = np.max(np.abs(w), axis=-1)
    scale = np.where(amax > 0, amax / 7.0, 1.0).astype(np.float16)
    s32 = scale.astype(np.float32)
    q = np.clip(np.round(w / np.maximum(s32[:, None], 1e-12)), -7, 7).astype(np.int8)
    return q, scale


def quant_per_row_int4_fp32scale(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row INT4 in [-7, +7] with FP32 row scales (for vocab table)."""
    amax = np.max(np.abs(w), axis=-1)
    scale = np.where(amax > 0, amax / 7.0, 1.0).astype(np.float32)
    q = np.clip(np.round(w / np.maximum(scale[:, None], 1e-12)), -7, 7).astype(np.int8)
    return q, scale


def quant_per_row_int8(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row INT8 in [-127, +127] with FP16 row scales."""
    amax = np.max(np.abs(w), axis=-1)
    scale = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float16)
    s32 = scale.astype(np.float32)
    q = np.clip(np.round(w / np.maximum(s32[:, None], 1e-12)), -127, 127).astype(np.int8)
    return q, scale


def quant_tensor_int8(v: np.ndarray) -> Tuple[np.ndarray, np.float16]:
    """Symmetric per-tensor INT8 in [-127, +127] with FP16 scalar scale."""
    amax = float(np.max(np.abs(v)))
    scale = np.float16(amax / 127.0 if amax > 0 else 1.0)
    s32 = float(scale)
    q = np.clip(np.round(v / max(s32, 1e-12)), -127, 127).astype(np.int8)
    return q, scale


def pack_int4_words(q: np.ndarray) -> np.ndarray:
    """Pack signed INT4 array (last dim multiple of 8) into little-endian uint32 words (8 nibbles/word)."""
    flat = q.reshape(-1)
    assert flat.size % 8 == 0
    nib = (flat.astype(np.int32) & 0xF).reshape(-1, 8)
    words = np.zeros(nib.shape[0], dtype=np.uint32)
    for i in range(8):
        words |= (nib[:, i].astype(np.uint32) << (4 * i))
    return words


def pack_int8_words(q: np.ndarray) -> np.ndarray:
    """Pack signed INT8 array (size multiple of 4) into little-endian uint32 words."""
    flat = q.reshape(-1)
    assert flat.size % 4 == 0
    b = (flat.astype(np.int32) & 0xFF).reshape(-1, 4)
    words = np.zeros(b.shape[0], dtype=np.uint32)
    for i in range(4):
        words |= (b[:, i].astype(np.uint32) << (8 * i))
    return words


def pack_fp16_words(arr: np.ndarray) -> np.ndarray:
    """Pack FP16 array into little-endian uint32 words (2 FP16s/word, padded if odd)."""
    flat = arr.astype(np.float16).reshape(-1)
    if flat.size % 2 == 1:
        flat = np.concatenate([flat, np.zeros(1, dtype=np.float16)])
    u16 = flat.view(np.uint16).reshape(-1, 2)
    return (u16[:, 0].astype(np.uint32) | (u16[:, 1].astype(np.uint32) << 16))


def pack_fp32_words(arr: np.ndarray) -> np.ndarray:
    return arr.astype(np.float32).reshape(-1).view(np.uint32).copy()


def export_model(out_dir: Path):
    if sys.byteorder != "little":
        raise RuntimeError("The original ROM uses a little-endian host")
    with np.load(SOURCE / "model.npz", allow_pickle=False) as archive:
        sd = dict(archive)
    tok = Tokenizer.from_file(str(SOURCE / "data_raw/tokenizer.json"))

    # Build linear ROM word image + exact address map
    words_list: List[np.ndarray] = []
    addr_map: Dict[str, Dict] = {}
    cursor = 0

    def add_region(name: str, w: np.ndarray, meta: Dict | None = None):
        nonlocal cursor
        w = w.astype(np.uint32).reshape(-1)
        addr_map[name] = {
            "word_offset": cursor,
            "num_words": int(w.size),
            "byte_offset": cursor * 4,
            "num_bytes": int(w.size * 4),
            **(meta or {}),
        }
        words_list.append(w)
        cursor += int(w.size)

    # 1. Quantize & pack the 14 shared block INT4 matrices (row-major; ffn_value stored column-major for ReLU^2 zero-skip!)
    block_mats = [
        ("receptance", (D, D), False),
        ("key", (D, D), False),
        ("value", (D, D), False),
        ("output", (D, D), False),
        ("ffn_key", (F, D), False),
        ("ffn_value", (D, F), True),   # column-major for ReLU-squared zero skipping
        ("w1", (32, D), False),
        ("w2", (D, 32), False),
        ("a1", (32, D), False),
        ("a2", (D, 32), False),
        ("v1", (32, D), False),
        ("v2", (D, 32), False),
        ("g1", (96, D), False),
        ("g2", (D, 96), False),
    ]

    for name, shape, col_major in block_mats:
        w = sd[f"blocks.0.{name}.weight"]
        assert w.shape == shape, f"{name}: {w.shape} != {shape}"
        q, s = quant_per_row_int4(w)
        packed = pack_int4_words(q.T if col_major else q)
        add_region(f"block.{name}.q4", packed, {"shape": list(shape), "layout": "col_major" if col_major else "row_major"})
        add_region(f"block.{name}.scale_f16", pack_fp16_words(s), {"len": int(s.size)})

    # 2. Vocabulary table (4096 x 128 INT4 + FP32 row scales) & split INT8 projections
    emb_q, emb_s = quant_per_row_int4_fp32scale(sd["emb.weight"])
    add_region("emb.q4", pack_int4_words(emb_q), {"shape": [VOCAB, RANK]})
    add_region("emb.scale_f32", pack_fp32_words(emb_s), {"len": VOCAB})

    ep_q, ep_s = quant_per_row_int8(sd["emb_proj"])
    add_region("emb_proj.q8", pack_int8_words(ep_q), {"shape": [RANK, D]})
    add_region("emb_proj.scale_f16", pack_fp16_words(ep_s), {"len": RANK})

    op_q, op_s = quant_per_row_int8(sd["out_proj"])
    add_region("out_proj.q8", pack_int8_words(op_q), {"shape": [RANK, D]})
    add_region("out_proj.scale_f16", pack_fp16_words(op_s), {"len": RANK})

    # 3. Side vectors (ln0, ln_out, 8x vecs, 8x gains) as INT8 + FP16 scale
    side_scales: List[np.float16] = []
    side_scale_idx: Dict[str, int] = {}

    def pack_side(name: str, arr: np.ndarray):
        q, s = quant_tensor_int8(arr)
        idx = len(side_scales)
        side_scales.append(s)
        side_scale_idx[name] = idx
        add_region(f"side.{name}.q8", pack_int8_words(q), {"len": int(arr.size), "scale_idx": idx})
        return q, s

    for k in ["ln0.weight", "ln0.bias", "ln_out.weight", "ln_out.bias"]:
        pack_side(k, sd[k])

    vec_names = [
        "ln1_w", "ln1_b", "ln2_w", "ln2_b",
        "x_r", "x_w", "x_k", "x_v", "x_a", "x_g",
        "w0", "a0", "v0", "k_k", "k_a", "r_k",
        "lnx_w", "lnx_b", "fx_k",
    ]
    gain_names = ["r", "k", "v", "o", "fk", "fv"]

    for p in range(PASSES):
        for vn in vec_names:
            k = f"vecs.{p}.{vn}"
            pack_side(k, sd[k])
        for gn in gain_names:
            k = f"gains.{p}.{gn}"
            pack_side(k, sd[k])

    add_region("side.scales_f16", pack_fp16_words(np.array(side_scales, dtype=np.float16)), {"len": len(side_scales)})

    # 4. Tokenizer UTF-8 byte table (offset table: 4096 uint16 offsets + raw UTF-8 bytes)
    tok_bytes = bytearray()
    tok_offsets = np.zeros(VOCAB + 1, dtype=np.uint16)
    for tid in range(VOCAB):
        tok_offsets[tid] = len(tok_bytes)
        s = tok.decode([tid], skip_special_tokens=False)
        tok_bytes.extend(s.encode("utf-8"))
    tok_offsets[VOCAB] = len(tok_bytes)
    while len(tok_bytes) % 4 != 0:
        tok_bytes.append(0)
    off_u32 = np.frombuffer(tok_offsets[:VOCAB].tobytes(), dtype=np.uint32).copy()
    tok_u32 = np.frombuffer(bytes(tok_bytes), dtype=np.uint32).copy()
    add_region("tok.offsets_u16", off_u32, {"vocab": VOCAB, "total_utf8_bytes": int(tok_offsets[VOCAB])})
    add_region("tok.utf8_bytes", tok_u32, {"len_bytes": len(tok_bytes)})

    # Concatenate and pad to exact 72 x 4,096 words
    rom_words = np.concatenate(words_list)
    used_words = int(rom_words.size)
    assert used_words <= TOTAL_ROM_WORDS, f"ROM overflow: {used_words} > {TOTAL_ROM_WORDS}"
    padded = np.zeros(TOTAL_ROM_WORDS, dtype=np.uint32)
    padded[:used_words] = rom_words

    # Write unified rom.bin and 72 individual bank hex files for simulation
    rom_dir = out_dir / "rom_banks"
    rom_dir.mkdir(exist_ok=True)
    rom_bytes = padded.tobytes()
    (out_dir / "rom.bin").write_bytes(rom_bytes)
    rom_sha256 = hashlib.sha256(rom_bytes).hexdigest()

    bank_hashes = []
    for b in range(NUM_ROM_BANKS):
        bw = padded[b * ROM_BANK_WORDS : (b + 1) * ROM_BANK_WORDS]
        bbytes = bw.tobytes()
        bank_hashes.append(hashlib.sha256(bbytes).hexdigest())
        hex_lines = [f"{int(x):08x}" for x in bw]
        (rom_dir / f"bank_{b:02d}.hex").write_text("\n".join(hex_lines) + "\n")

    manifest = {
        "model": "w13_L1x3_headB",
        "d": D,
        "head": HEAD,
        "n_heads": N_HEADS,
        "ffn": F,
        "rank": RANK,
        "vocab": VOCAB,
        "passes": PASSES,
        "rom_banks": NUM_ROM_BANKS,
        "words_per_bank": ROM_BANK_WORDS,
        "used_words": used_words,
        "total_words": TOTAL_ROM_WORDS,
        "used_bytes": used_words * 4,
        "free_bytes": (TOTAL_ROM_WORDS - used_words) * 4,
        "utilization_pct": round(100.0 * used_words / TOTAL_ROM_WORDS, 2),
        "rom_sha256": rom_sha256,
        "bank_sha256": bank_hashes,
        "regions": addr_map,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Packed W13 into {used_words:,} / {TOTAL_ROM_WORDS:,} words "
          f"({used_words*4:,} B / {TOTAL_ROM_WORDS*4:,} B, {manifest['utilization_pct']}%, "
          f"{manifest['free_bytes']:,} B free across {NUM_ROM_BANKS} x rom128_bank)")
    print(f"ROM SHA-256: {rom_sha256}")

    expected = json.loads((SOURCE / "manifest.json").read_text())
    if manifest != expected or rom_bytes != (SOURCE / "rom.bin").read_bytes():
        raise ValueError("Packing differs from the reference ROM or address map")
    print("PASS all 72 banks and region offsets match the release")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new output directory")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    export_model(args.directory)
