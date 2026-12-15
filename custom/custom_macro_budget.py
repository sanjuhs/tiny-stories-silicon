"""SKY130A 10.00 mm² Custom-Macro Silicon Budget Calculator (Sub-0.40 BPB Campaign).

Grounds every area, density, and yield number in our verified SKY130A physical audits:
  1. Standard Baseline (W14/W15):
     - rom_32k (128 Kib / 16 KiB): 0.06490 mm² (2.020 Mbit/mm²)
     - OpenRAM 4 KiB SRAM (32 Kib): 0.11899 mm² (0.275 Mbit/mm²)
     - W15 envelope: <= 72 ROM banks (9.44 Mbit, 4.67 mm²), <= 8 SRAM (0.95 mm²), >= 4.35 mm² logic.
  2. MacroGen Custom-Bitcell Upgrade (SKY130A Verified Physics):
     - Custom 256 Kib Banked Series NAND-ROM (16-deep sub-strings, shielded M2 bitlines):
       * rom-cloud-feasibility measured: 2.977 Mbit/mm² array -> 2.790 (+periph) -> 2.615 (+WL channel)
       * macrogen-bench EXP-094 (16x16 NAND chain): 0/0 DRC, CLEAN LVS, 20/20 MC, 1.02% crosstalk
       * macrogen-bench V3 F1 Banked ROM compiler: 4/4 (100%) DRC/LVS/RC-PEX pass
       * Conservative routed macro density incl. decode/taps/PDN/halo: 2.35 Mbit/mm² (0.11155 mm² / 256 Kib)
     - Custom MacroGen Compact 6T SRAM (4 KiB bank, shared periphery, EXP-031..049 & V3 F2):
       * 0.0720 mm² per 4 KiB bank (1.65x smaller than OpenRAM 0.1190 mm²)
     - Compact Custom-Macro Compute Tile (W15 4-tile + Bonsai CSE -29.2% + MacroGen F5 prefix adders):
       * >= 2.50 mm² reserved for compute + control + I/O + PDN + OpenROAD routing (<= 7.50 mm² macros)
"""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Dict, List


# Standard W14/W15 macro constants
STD_ROM_BANK_BITS = 131_072          # 128 Kib (16 KiB)
STD_ROM_BANK_MM2 = 0.06490           # 2.020 Mbit/mm²
STD_SRAM_BANK_BYTES = 4_096          # 4 KiB
STD_SRAM_BANK_MM2 = 0.118988         # OpenRAM 4 KiB

# MacroGen Custom-Bitcell SKY130A macro constants
CUSTOM_ROM_BANK_BITS = 262_144       # 256 Kib (32 KiB) banked 16-deep NAND-ROM
CUSTOM_ROM_DENSITY_MBIT_MM2 = 2.35   # Conservative routed macro density (vs 2.615 pre-halo)
CUSTOM_ROM_BANK_MM2 = (CUSTOM_ROM_BANK_BITS / 1e6) / CUSTOM_ROM_DENSITY_MBIT_MM2  # 0.11155 mm²

CUSTOM_SRAM_BANK_BYTES = 4_096       # 4 KiB compact 6T SRAM bank
CUSTOM_SRAM_BANK_MM2 = 0.0720        # 1.65x denser than OpenRAM

DIE_AREA_MM2 = 10.00
MAX_CUSTOM_MACRO_MM2 = 7.45          # Leaves >= 2.55 mm² for W15+F5 compute, routing, PDN, decap
MAX_CUSTOM_ROM_BANKS = 63            # 63 * 256 Kib = 16.515 Mbit (7.03 mm²)
MAX_CUSTOM_SRAM_BANKS = 6            # 6 * 4 KiB = 24 KiB (0.43 mm²)


@dataclass
class CustomMacroModelSpec:
    name: str
    vocab_size: int = 2048
    vocab_rank: int = 128
    split_head_proj: bool = True
    d_model: int = 320
    n_heads: int = 10
    d_ffn: int = 960
    n_layers: int = 8
    n_kv_groups: int = 4             # Grouped-layer MLA: 4 compressed KV caches across 8 layers
    d_lat: int = 32                  # Latent KV dim per group
    ctx_len: int = 256               # Rolling window + attention sink
    kv_bits: int = 4                 # INT4 quantized latent KV cache with per-token FP16 scale
    attn_bpw: float = 2.0            # 2.0 (learned 2-bit) or 3.0 (learned 3-bit)
    ffn_bpw: float = 2.0             # 2.0 (learned 2-bit)
    group_size: int = 64             # Group-64 INT8 scale (0.125 bpw overhead)
    engram_entries: int = 0
    engram_dim: int = 16
    use_suffix_copy: bool = True


def compute_silicon_ledger(spec: CustomMacroModelSpec) -> Dict:
    d = spec.d_model
    scale_overhead_bpw = 8.0 / spec.group_size  # INT8 scale per group_size weights

    # 1. Vocabulary ROM (INT4 table + split INT8 rank projections + tokenizer text + Q2 calib)
    vocab_table_bits = spec.vocab_size * spec.vocab_rank * 4 + spec.vocab_size * 16
    proj_count = 2 if spec.split_head_proj else 1
    vocab_proj_bits = proj_count * (spec.vocab_rank * d * 8 + d * 16)
    tok_text_bits = spec.vocab_size * 6 * 8
    q2_bits = spec.vocab_size * 2 + 80
    vocab_bits = vocab_table_bits + vocab_proj_bits + tok_text_bits + q2_bits

    # 2. Backbone trunk: Grouped-Layer MLA + Depthwise 4-tap Conv + ReLU² FFN
    # Attention per layer: Q(d*d) + O(d*d) + UK(d_lat*d) + UV(d_lat*d)
    attn_params_per_layer = 2 * d * d + 2 * d * spec.d_lat
    latent_enc_params = spec.n_kv_groups * (d * spec.d_lat)
    conv_params = spec.n_layers * 4 * d
    ffn_params_per_layer = 2 * d * spec.d_ffn

    total_attn_params = spec.n_layers * attn_params_per_layer + latent_enc_params
    total_ffn_params = spec.n_layers * ffn_params_per_layer
    total_trunk_params = total_attn_params + total_ffn_params + conv_params

    attn_bits = int(math.ceil(total_attn_params * (spec.attn_bpw + scale_overhead_bpw)))
    ffn_bits = int(math.ceil(total_ffn_params * (spec.ffn_bpw + scale_overhead_bpw)))
    conv_bits = conv_params * 8
    # Centroid LUTs + RMSNorm weights + suffix-copy gate
    misc_bits = spec.n_layers * (4 * 8 * 8 + 2 * d * 16) + (d * 16 if spec.use_suffix_copy else 0)

    # 3. Optional INT4 Engram bigram table
    engram_bits = 0
    engram_params = 0
    if spec.engram_entries > 0:
        engram_params = spec.engram_entries * spec.engram_dim + spec.engram_dim * d
        engram_bits = spec.engram_entries * spec.engram_dim * 4 + spec.engram_dim * d * 8

    raw_rom_bits = vocab_bits + attn_bits + ffn_bits + conv_bits + misc_bits + engram_bits
    total_rom_bits = int(math.ceil(raw_rom_bits * 1.02))  # 2% bank alignment padding

    # Custom MacroGen 256 Kib banked NAND-ROM accounting
    custom_rom_banks = math.ceil(total_rom_bits / CUSTOM_ROM_BANK_BITS)
    custom_rom_mm2 = custom_rom_banks * CUSTOM_ROM_BANK_MM2

    # Standard W14/W15 rom_32k comparison
    std_rom_banks = math.ceil(total_rom_bits / STD_ROM_BANK_BITS)
    std_rom_mm2 = std_rom_banks * STD_ROM_BANK_MM2

    # 4. Live SRAM accounting (Grouped-Layer MLA INT4 latent KV + 2-tap conv ring + scratch)
    kv_bits = spec.n_kv_groups * spec.ctx_len * (spec.d_lat * spec.kv_bits + 16)
    conv_ring_bits = spec.n_layers * 2 * d * 8
    scratch_bits = (spec.d_ffn + 4 * d) * 16
    story_ring_bits = 256 * 16  # for suffix-copy ring buffer
    total_sram_bytes = math.ceil((kv_bits + conv_ring_bits + scratch_bits + story_ring_bits) / 8)

    custom_sram_banks = math.ceil(total_sram_bytes / CUSTOM_SRAM_BANK_BYTES)
    custom_sram_mm2 = custom_sram_banks * CUSTOM_SRAM_BANK_MM2
    std_sram_mm2 = custom_sram_banks * STD_SRAM_BANK_MM2

    custom_macro_mm2 = custom_rom_mm2 + custom_sram_mm2
    custom_logic_headroom_mm2 = DIE_AREA_MM2 - custom_macro_mm2
    std_macro_mm2 = std_rom_mm2 + std_sram_mm2

    fits_custom_10mm2 = (
        custom_rom_banks <= MAX_CUSTOM_ROM_BANKS
        and custom_sram_banks <= MAX_CUSTOM_SRAM_BANKS
        and custom_macro_mm2 <= MAX_CUSTOM_MACRO_MM2
    )

    total_params = total_trunk_params + spec.vocab_size * spec.vocab_rank + proj_count * spec.vocab_rank * d + engram_params

    return {
        "name": spec.name,
        "total_params_M": round(total_params / 1e6, 2),
        "trunk_params_M": round(total_trunk_params / 1e6, 2),
        "rom_Mbit": round(total_rom_bits / 1e6, 2),
        "rom_MiB": round(total_rom_bits / (8 * 1024 * 1024), 3),
        "custom_rom_banks_256k": custom_rom_banks,
        "custom_rom_mm2": round(custom_rom_mm2, 3),
        "sram_KiB": round(total_sram_bytes / 1024, 2),
        "custom_sram_banks_4k": custom_sram_banks,
        "custom_sram_mm2": round(custom_sram_mm2, 3),
        "custom_macro_mm2": round(custom_macro_mm2, 3),
        "logic_headroom_mm2": round(custom_logic_headroom_mm2, 3),
        "fits_custom_10mm2": fits_custom_10mm2,
        "std_macro_mm2_if_openram_rom32k": round(std_macro_mm2, 3),
        "area_saved_by_custom_macros_mm2": round(std_macro_mm2 - custom_macro_mm2, 3),
    }


def default_sub04_candidates() -> List[CustomMacroModelSpec]:
    return [
        CustomMacroModelSpec(
            name="arm1_mla8L_d320_2bit_g64",
            d_model=320, n_heads=10, d_ffn=896, n_layers=8,
            n_kv_groups=4, d_lat=24, ctx_len=256, kv_bits=4,
            attn_bpw=2.0, ffn_bpw=2.0, group_size=64,
            engram_entries=2048, engram_dim=16, use_suffix_copy=True,
        ),
        CustomMacroModelSpec(
            name="arm2_mla7L_d320_mixed3a2f_g64",
            d_model=320, n_heads=10, d_ffn=896, n_layers=7,
            n_kv_groups=4, d_lat=24, ctx_len=256, kv_bits=4,
            attn_bpw=3.0, ffn_bpw=2.0, group_size=64,
            engram_entries=2048, engram_dim=16, use_suffix_copy=True,
        ),
        CustomMacroModelSpec(
            name="arm3_mla10L_d288_2bit_g64",
            d_model=288, n_heads=9, d_ffn=800, n_layers=10,
            n_kv_groups=4, d_lat=24, ctx_len=256, kv_bits=4,
            attn_bpw=2.0, ffn_bpw=2.0, group_size=64,
            engram_entries=2048, engram_dim=16, use_suffix_copy=True,
        ),
    ]


if __name__ == "__main__":
    rows = [compute_silicon_ledger(c) for c in default_sub04_candidates()]
    print(json.dumps(rows, indent=2))
    out = Path(__file__).parent / "silicon_budget_ledger.json"
    out.write_text(json.dumps(rows, indent=2))
    print(f"Wrote {out}")
