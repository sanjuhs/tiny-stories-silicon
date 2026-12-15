"""Sky130 10 mm² Silicon & Memory Budget Calculator for Goal A (TinyStories <= 0.40 BPB).

Supports:
  - Standard RWKV-style recurrent blocks (all layers have WKV state)
  - Few-State RWKV (W16 trick: only `n_tmix_layers` have WKV state; rest are fast local-conv + FFN)
  - Cross-Layer MLA / YOCO-style Latent Attention (1 shared `mla_latent_dim`-dim KV cache in SRAM!)
"""

from dataclasses import dataclass
import math
from typing import Dict

ROM_BANK_BYTES = 16_384
ROM_BANK_BITS = ROM_BANK_BYTES * 8  # 131,072 bits (128 Kib)
ROM_BANK_MM2 = 0.220 * 0.295        # 0.06490 mm²

SRAM_BANK_BYTES = 4_096             # 1,024 x 32-bit words (32 Kib)
SRAM_BANK_MM2 = 0.387870 * 0.306775 # 0.118988 mm²

# Hard W15-safe silicon gates (leaving >= 4.35 mm² for standard-cell logic, routing, PDN, decap)
MAX_ROM_BANKS = 72
MAX_SRAM_BANKS = 8
MAX_MACRO_MM2 = 5.65

CODEC_BPW = {
    "int4": 4.0,
    "mixed_twn_int4": 2.35,
    "learned_2bit": 2.0,
    "vq_learned_2b": 2.0,
    "ternary_5pb": 1.6,
    "vq_lfsr_1b": 1.0,
}


@dataclass
class ChipConfig:
    name: str
    arch: str = "rwkv"             # "rwkv" or "mla"
    vocab_size: int = 2048
    vocab_rank: int = 128
    split_head_proj: bool = True
    d_model: int = 256
    n_heads: int = 16
    d_ffn: int = 960
    unique_blocks: int = 4
    n_passes: int = 4
    n_tmix_layers: int = -1        # -1 => all passes have WKV; else only that many passes (W16 few-state!)
    mla_latent_dim: int = 32       # for arch="mla": shared compressed latent dim per token
    mla_ctx_len: int = 256         # for arch="mla": exact attention window in SRAM
    mla_kv_bits: int = 8           # INT8 (8) or Q4 (4) latent KV cache
    codec: str = "learned_2bit"
    lora_rank: int = 0
    state_bits: float = 5.5
    use_suffix_copy: bool = True
    engram_entries: int = 0
    engram_dim: int = 16


def estimate_budget(cfg: ChipConfig) -> Dict:
    assert cfg.codec in CODEC_BPW, f"Unknown codec {cfg.codec}"
    bpw = CODEC_BPW[cfg.codec]
    d = cfg.d_model
    d_ffn = cfg.d_ffn
    head_dim = d // cfg.n_heads
    n_tmix = cfg.n_passes if cfg.n_tmix_layers < 0 else cfg.n_tmix_layers

    # 1. Vocabulary table (INT4) + split/tied rank projections (INT8) + text + Q2 calibration
    vocab_table_bits = cfg.vocab_size * cfg.vocab_rank * 4 + cfg.vocab_size * 16
    proj_count = 2 if cfg.split_head_proj else 1
    vocab_proj_bits = proj_count * (cfg.vocab_rank * d * 8 + d * 16)
    tokenizer_text_bits = cfg.vocab_size * 6 * 8
    q2_calib_bits = cfg.vocab_size * 2 + 80
    vocab_total_bits = vocab_table_bits + vocab_proj_bits + tokenizer_text_bits + q2_calib_bits

    # 2. Backbone trunk weights
    if cfg.arch == "mla":
        # Shared latent encoder W_c (d * d_lat) + per-block MLA Q, UK, UV, O + ReLU² FFN
        # Q: d*d, UK: d_lat*d, UV: d_lat*d, O: d*d -> 2*d*d + 2*d*d_lat
        attn_params_per_block = 2 * d * d + 2 * d * cfg.mla_latent_dim + 4 * d  # +4-tap conv
        ffn_params_per_block = 2 * d * d_ffn
        trunk_params_per_block = attn_params_per_block + ffn_params_per_block
        unique_trunk_params = cfg.unique_blocks * trunk_params_per_block + d * cfg.mla_latent_dim
        effective_trunk_params = cfg.n_passes * trunk_params_per_block + d * cfg.mla_latent_dim
        rows_per_block = 4 * d + d_ffn
    else:
        # RWKV: full TimeMix on n_tmix layers, lightweight 4-tap conv + FFN on remaining layers
        full_attn = int(5.5 * d * d)
        conv_only = 4 * d
        ffn_params = 2 * d * d_ffn
        # Count unique full-tmix vs conv-only blocks
        u_tmix = min(cfg.unique_blocks, n_tmix)
        u_conv = cfg.unique_blocks - u_tmix
        unique_trunk_params = u_tmix * (full_attn + ffn_params) + u_conv * (conv_only + ffn_params)
        effective_trunk_params = n_tmix * (full_attn + ffn_params) + (cfg.n_passes - n_tmix) * (conv_only + ffn_params)
        rows_per_block = 7 * d + d_ffn

    trunk_bits = int(math.ceil(unique_trunk_params * bpw)) + cfg.unique_blocks * rows_per_block * 16

    codebook_bits = 0
    if cfg.codec == "vq_learned_2b":
        codebook_bits = 256 * 4 * 8 * cfg.unique_blocks
    elif cfg.codec == "learned_2bit":
        codebook_bits = cfg.unique_blocks * rows_per_block * 4 * 8

    pass_vec_bits = cfg.n_passes * (12 * d * 8 + 12 * 16)
    lora_params = 0
    lora_bits = 0
    if cfg.lora_rank > 0:
        lora_per_pass = 4 * (2 * d * cfg.lora_rank) + 2 * (d + d_ffn) * cfg.lora_rank
        lora_params = cfg.n_passes * lora_per_pass
        lora_bits = lora_params * 4 + cfg.n_passes * 6 * cfg.lora_rank * 16

    engram_bits = 0
    if cfg.engram_entries > 0:
        engram_bits = cfg.engram_entries * cfg.engram_dim * 4 + cfg.engram_dim * d * 8

    raw_rom_bits = vocab_total_bits + trunk_bits + codebook_bits + pass_vec_bits + lora_bits + engram_bits
    total_rom_bits = int(math.ceil(raw_rom_bits * 1.03))
    rom_banks = math.ceil(total_rom_bits / ROM_BANK_BITS)
    rom_mm2 = rom_banks * ROM_BANK_MM2

    # 3. SRAM budget
    if cfg.arch == "mla":
        # Shared cross-layer latent KV cache: ctx_len * d_latent * mla_kv_bits + per-token FP16 scale
        state_bits_total = cfg.mla_ctx_len * (cfg.mla_latent_dim * cfg.mla_kv_bits + 16)
        shift_bits_total = cfg.n_passes * 4 * d * 8  # tiny 4-tap conv ring buffer
    else:
        state_bits_total = n_tmix * (cfg.n_heads * head_dim * head_dim * cfg.state_bits + d * 16)
        shift_bits_total = cfg.n_passes * 2 * d * 6

    scratch_bits = (d_ffn + 4 * d) * 16
    story_ring_bits = 256 * 16
    total_sram_bytes = math.ceil((state_bits_total + shift_bits_total + scratch_bits + story_ring_bits) / 8)
    sram_banks = math.ceil(total_sram_bytes / SRAM_BANK_BYTES)
    sram_mm2 = sram_banks * SRAM_BANK_MM2

    macro_mm2 = rom_mm2 + sram_mm2
    remaining_mm2 = 10.0 - macro_mm2
    fits = (rom_banks <= MAX_ROM_BANKS) and (sram_banks <= MAX_SRAM_BANKS) and (macro_mm2 <= MAX_MACRO_MM2)

    return {
        "name": cfg.name,
        "arch": cfg.arch,
        "codec": cfg.codec,
        "vocab": cfg.vocab_size,
        "shape": f"{cfg.arch} d{d} U{cfg.unique_blocks}xP{cfg.n_passes} ffn{d_ffn}",
        "unique_params_M": round((unique_trunk_params + cfg.vocab_size * cfg.vocab_rank + lora_params) / 1e6, 2),
        "effective_params_M": round((effective_trunk_params + cfg.vocab_size * cfg.vocab_rank + lora_params) / 1e6, 2),
        "rom_Mbit": round(total_rom_bits / 1e6, 2),
        "rom_banks": rom_banks,
        "sram_KiB": round(total_sram_bytes / 1024, 1),
        "sram_banks": sram_banks,
        "macro_mm2": round(macro_mm2, 2),
        "logic_headroom_mm2": round(remaining_mm2, 2),
        "fits_gate": fits,
    }


def default_stage1_candidates():
    return [
        ChipConfig("W14-ref (99 ROM, OVERFLOW)", arch="rwkv", vocab_size=4096, d_model=256, d_ffn=960,
                   unique_blocks=6, n_passes=6, codec="mixed_twn_int4"),
        ChipConfig("S1-MLA: Cross-Layer MLA 2b", arch="mla", vocab_size=2048, d_model=256, d_ffn=960,
                   unique_blocks=5, n_passes=5, mla_latent_dim=32, mla_ctx_len=256, mla_kv_bits=8, codec="learned_2bit"),
        ChipConfig("S1-FS: Few-State RWKV (2/6)", arch="rwkv", vocab_size=2048, d_model=256, d_ffn=800,
                   unique_blocks=6, n_passes=6, n_tmix_layers=2, codec="learned_2bit"),
        ChipConfig("S1-A: Mixed TWN/INT4 RWKV", arch="rwkv", vocab_size=2048, d_model=256, d_ffn=768,
                   unique_blocks=4, n_passes=4, codec="mixed_twn_int4"),
        ChipConfig("S1-B: Learned 2-bit RWKV", arch="rwkv", vocab_size=2048, d_model=256, d_ffn=960,
                   unique_blocks=4, n_passes=4, codec="learned_2bit"),
        ChipConfig("S1-C: Learned 2b VQ RWKV", arch="rwkv", vocab_size=2048, d_model=256, d_ffn=960,
                   unique_blocks=4, n_passes=4, codec="vq_learned_2b"),
        ChipConfig("S1-D: Galois LFSR 1b RWKV", arch="rwkv", vocab_size=2048, d_model=256, d_ffn=960,
                   unique_blocks=6, n_passes=6, codec="vq_lfsr_1b"),
        ChipConfig("S1-E: Looped 3x2 + LoRA-16", arch="rwkv", vocab_size=2048, d_model=256, d_ffn=960,
                   unique_blocks=3, n_passes=6, codec="learned_2bit", lora_rank=16),
        ChipConfig("S1-F: Looped 3x2 + Engram", arch="rwkv", vocab_size=2048, d_model=256, d_ffn=960,
                   unique_blocks=3, n_passes=6, codec="learned_2bit", lora_rank=8, engram_entries=4096),
    ]


if __name__ == "__main__":
    print(f"Sky130 Gate: ROM <= {MAX_ROM_BANKS} banks, SRAM <= {MAX_SRAM_BANKS} banks, Macros <= {MAX_MACRO_MM2} mm²\n")
    header = f"{'Candidate':<28} {'Shape':<26} {'Uniq/Eff M':>11} {'ROM(bk)':>8} {'SRAM(bk)':>9} {'Macro':>7} {'Free':>6} {'Gate':>6}"
    print(header)
    print("-" * len(header))
    for cfg in default_stage1_candidates():
        r = estimate_budget(cfg)
        status = "PASS" if r["fits_gate"] else "FAIL"
        print(
            f"{r['name']:<28} {r['shape']:<26} "
            f"{r['unique_params_M']:>4.2f}/{r['effective_params_M']:<5.2f} "
            f"{r['rom_banks']:>8d} {r['sram_banks']:>9d} "
            f"{r['macro_mm2']:>6.2f} {r['logic_headroom_mm2']:>6.2f} {status:>6}"
        )
