"""Generate high-resolution morning loss-curve plots for all Goal A overnight experiments."""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent / "results"
PLOTS = ROOT / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)


def load_jsonl(p: Path):
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


# 1. Stage 0 Teachers: Transformer V=2048 vs V=4096 vs RWKV V=2048
fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
s0_runs = [
    (ROOT / "stage0_stage1/work/stage0/transformer_v2048/metrics.jsonl", "40M Transformer (V=2048)", "#1f77b4", "-"),
    (ROOT / "stage0_stage1/work/stage0/transformer_v4096/metrics.jsonl", "40M Transformer (V=4096)", "#2ca02c", "--"),
    (ROOT / "stage0_stage1/work/stage0/rwkv_v2048/metrics.jsonl", "40M RWKV (V=2048)", "#d62728", "-."),
]
for p, label, col, ls in s0_runs:
    rows = load_jsonl(p)
    if rows:
        ax.plot([r["tokens_M"] for r in rows], [r["val_bpb"] for r in rows], marker="o", ms=4, color=col, ls=ls, lw=2, label=f"{label} (best {min(r['val_bpb'] for r in rows):.4f})")
ax.set_xlabel("Training Tokens (Millions)")
ax.set_ylabel("Validation BPB (bits / UTF-8 byte) ↓")
ax.set_title("Stage 0 Teachers: Transformer vs RWKV & V=2048 vs V=4096 (HF TinyStories v1)")
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(PLOTS / "stage0_teachers.png")
plt.close(fig)

# 2. Equal-ROM Bakeoff (16 Chip Architectures @ 32.8M tokens, <= 72 ROM / <= 8 SRAM)
bakeoff_paths = [
    ("learned_2bit (RWKV 4L, 72 ROM)", ROOT / "stage0_stage1/work/stage1/learned_2bit_v2048_copy/metrics.jsonl", "#1f77b4"),
    ("mla_2bit + copy (5L, 69 ROM)", ROOT / "stage0_stage1/work/stage1/mla_2bit_v2048_copy/metrics.jsonl", "#2ca02c"),
    ("champ_mla_fwht (5L, 69 ROM)", ROOT / "overnight/work/wave3/champ_mla_fwht/metrics.jsonl", "#17becf"),
    ("looped_engram (3x2, 68 ROM)", ROOT / "stage0_stage1/work/stage1/looped_engram_v2048_copy/metrics.jsonl", "#9467bd"),
    ("looped_lora (3x2, 72 ROM)", ROOT / "stage0_stage1/work/stage1/looped_lora_v2048_copy/metrics.jsonl", "#8c564b"),
    ("mla_2bit NO copy (69 ROM)", ROOT / "stage0_stage1/work/stage1/mla_2bit_v2048_nocopy/metrics.jsonl", "#bcbd22"),
    ("wave2_mla_int4basis_fwht (62 ROM)", ROOT / "stage0_stage1/work/stage1/wave2_mla_int4basis_fwht/metrics.jsonl", "#e377c2"),
    ("fewstate_rwkv_2bit (2/6, 4 SRAM)", ROOT / "stage0_stage1/work/stage1/fewstate_rwkv_2bit_v2048_copy/metrics.jsonl", "#ff7f0e"),
    ("vq_learned_2b (256x4, 70 ROM)", ROOT / "stage0_stage1/work/stage1/vq_learned_2b_v2048_copy/metrics.jsonl", "#7f7f7f"),
    ("looped_mla_9p_lora (9P, 66 ROM)", ROOT / "overnight/work/wave3/looped_mla_9p_lora_fwht/metrics.jsonl", "#aec7e8"),
    ("mixed_twn_int4 (W14-style, 72 ROM)", ROOT / "stage0_stage1/work/stage1/mixed_twn_int4_v2048_copy/metrics.jsonl", "#ffbb78"),
    ("vq_lfsr_1b (Galois-LFSR, 57 ROM)", ROOT / "stage0_stage1/work/stage1/vq_lfsr_1b_v2048_copy/metrics.jsonl", "#d62728"),
    ("hyper_shared_core_20M (Native Hyper)", ROOT / "overnight/work/wave3/hyper_shared_core_20M/metrics.jsonl", "#8b0000"),
    ("monarch_int4_mla_8L (15M eff)", ROOT / "overnight/work/wave3/monarch_int4_mla_8L/metrics.jsonl", "#555555"),
    ("hyper_tile_gen_10M (MLP TileGen)", ROOT / "overnight/work/wave3/hyper_tile_gen_10M/metrics.jsonl", "#000000"),
]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.5), dpi=150)
bests = []
for label, p, col in bakeoff_paths:
    rows = load_jsonl(p)
    if rows:
        best = min(r["val_bpb"] for r in rows)
        bests.append((label, best, col))
        ax1.plot([r["tokens_M"] for r in rows], [r["val_bpb"] for r in rows], lw=1.7, color=col, label=f"{label}: {best:.4f}")

ax1.set_xlabel("Training Tokens (Millions)")
ax1.set_ylabel("Validation BPB ↓")
ax1.set_title("Equal-ROM Bakeoff Learning Curves (<= 72 ROM, <= 8 SRAM)")
ax1.grid(True, alpha=0.3)
ax1.legend(fontsize=7.5, loc="upper right")

bests.sort(key=lambda x: x[1])
ax2.barh([b[0] for b in bests][::-1], [b[1] for b in bests][::-1], color=[b[2] for b in bests][::-1])
ax2.set_xlim(0.84, 1.03)
ax2.set_xlabel("Best Validation BPB @ 32.8M Tokens ↓")
ax2.set_title("15-Architecture Ranking (Direct 2-Bit & MLA vs Hypernetworks/LFSR)")
ax2.grid(True, axis="x", alpha=0.3)
for idx, (_, val, _) in enumerate(bests[::-1]):
    ax2.text(val + 0.002, idx, f"{val:.4f}", va="center", fontsize=8)
fig.tight_layout()
fig.savefig(PLOTS / "stage1_wave3_bakeoff.png")
plt.close(fig)

# 3. Stage 2 Full-Scale Overnight Push + Canonical TinyStoriesV2-GPT4 Curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=150)

# Left: HF TinyStories v1 long runs
for label, p, col, ls in [
    ("40M Teacher (V=2048 long)", ROOT / "overnight/work/stage0/transformer_v2048_long/metrics.jsonl", "#1f77b4", "--"),
    ("Champion: champ_mla_fwht (69 ROM, 328M)", ROOT / "overnight/work/stage2/champion_champ_mla_fwht_328M/metrics.jsonl", "#2ca02c", "-"),
    ("Runner-up: looped_mla_9p_lora (66 ROM, 200M)", ROOT / "overnight/work/stage2/runnerup_looped_mla_9p_lora_fwht_200M/metrics.jsonl", "#ff7f0e", "-."),
]:
    rows = load_jsonl(p)
    if rows:
        ax1.plot([r["tokens_M"] for r in rows], [r["val_bpb"] for r in rows], marker="o", ms=3, lw=2, color=col, ls=ls, label=f"{label} (best {min(r['val_bpb'] for r in rows):.4f})")
ax1.set_xlabel("Training Tokens (Millions)")
ax1.set_ylabel("Validation BPB ↓")
ax1.set_title("Stage 2 Overnight Scaling (HF TinyStories v1)")
ax1.grid(True, alpha=0.3)
ax1.legend(fontsize=8.5)

# Right: Canonical TinyStoriesV2-GPT4 push
for label, p, col, ls in [
    ("40M Teacher (V=2048, V2-GPT4)", ROOT / "v2_gpt4/work/v2_gpt4_push/teacher_v2_gpt4/metrics.jsonl", "#1f77b4", "--"),
    ("Champion: champ_mla_fwht (69 ROM, V2-GPT4)", ROOT / "v2_gpt4/work/v2_gpt4_push/champion_mla_fwht_v2_gpt4/metrics.jsonl", "#2ca02c", "-"),
]:
    rows = load_jsonl(p)
    if rows:
        ax2.plot([r["tokens_M"] for r in rows], [r["canon_v2_bpb"] for r in rows], marker="o", ms=3, lw=2, color=col, ls=ls, label=f"{label} (best {min(r['canon_v2_bpb'] for r in rows):.4f})")
ax2.axhline(0.4631, color="gray", ls=":", lw=1.5, label="W14 ref (0.4631, 99 ROM overflow)")
ax2.axhline(0.4000, color="red", ls="--", lw=1.5, label="Goal A target (0.4000 BPB)")
ax2.set_xlabel("V2-GPT4 Fine-Tuning Tokens (Millions)")
ax2.set_ylabel("Canonical TinyStoriesV2-GPT4 BPB (5k stories) ↓")
ax2.set_title("Canonical TinyStoriesV2-GPT4 Push (69 ROM / 5 SRAM)")
ax2.grid(True, alpha=0.3)
ax2.legend(fontsize=8.5)

fig.tight_layout()
fig.savefig(PLOTS / "stage2_and_v2_gpt4.png")
plt.close(fig)
print("Generated all 3 plots in", PLOTS)
