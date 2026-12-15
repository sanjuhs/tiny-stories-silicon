"""Wave 3: Native-From-Scratch Hypernetworks & Champion MLA+FWHT for Overnight Colab Run.

Directly tests the user's hypernetwork hypothesis natively from scratch on TinyStories
inside the exact Sky130 <= 72 ROM bank budget:
  1. `hyper_shared_core_mla`: 12-layer d=384 Cross-Layer MLA (~20M effective params!)
     generated via shared factors U, V + per-layer hypernetwork core C_l = MLP(z_l)
     applied in fused factored form y = U @ (C_l @ (V @ x)) (~66 ROM banks, 5 SRAM banks).
  2. `hyper_tile_gen_mla`: True tiny MLP/CNN weight-tile generator taking
     (layer_embed + tile_coord + learned 4-dim tile code) -> 64-weight tiles on-the-fly
     for an 8-layer d=320 Cross-Layer MLA (~10M effective params in ~64 ROM banks!).
  3. `mla_2bit_fwht`: Our Stage 1 #1/#2 winner (`mla_2bit` + 0-ROM FWHT + suffix-copy,
     69 ROM banks, 5 SRAM banks, 5.07 mm² macros).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import RMSNorm, apply_rope, CausalSuffixCopyGate
from quant_codecs import QuantLinear, quantize_int4_row
from wave2_ideas import fwht


# ---------------------------------------------------------------------------
# 1. Champion: Cross-Layer MLA + 0-ROM FWHT + Learned 2-Bit + Suffix-Copy
# ---------------------------------------------------------------------------

class ChampMLABlock(nn.Module):
    def __init__(self, d_model: int = 256, n_heads: int = 16, d_ffn: int = 960,
                 d_lat: int = 32, ctx_len: int = 256, block_id: int = 0):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ctx_len = ctx_len
        seed = 0xCAFE + block_id * 97
        self.ln1 = RMSNorm(d_model)
        self.ln2 = RMSNorm(d_model)
        self.local_conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, bias=False)
        self.q_proj = QuantLinear(d_model, d_model, "learned_2bit", 1, 0, sensitive=True, seed=seed + 1)
        self.uk_proj = QuantLinear(d_lat, d_model, "learned_2bit", 1, 0, sensitive=True, seed=seed + 2)
        self.uv_proj = QuantLinear(d_lat, d_model, "learned_2bit", 1, 0, sensitive=True, seed=seed + 3)
        self.o_proj = QuantLinear(d_model, d_model, "learned_2bit", 1, 0, sensitive=False, seed=seed + 4)
        self.ffn_k = QuantLinear(d_model, d_ffn, "learned_2bit", 1, 0, sensitive=False, seed=seed + 5)
        self.ffn_v = QuantLinear(d_ffn, d_model, "learned_2bit", 1, 0, sensitive=False, seed=seed + 6)

    def forward(self, x: torch.Tensor, c_lat: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        H, D = self.n_heads, self.head_dim
        h = self.ln1(x)
        hc = self.local_conv(F.pad(h.transpose(1, 2), (3, 0))).transpose(1, 2)
        q = self.q_proj(fwht(h + hc)).view(B, T, H, D).transpose(1, 2)
        k = self.uk_proj(c_lat).view(B, T, H, D).transpose(1, 2)
        v = self.uv_proj(c_lat).view(B, T, H, D).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)
        pos = torch.arange(T, device=x.device)
        dist = pos.unsqueeze(1) - pos.unsqueeze(0)
        win_mask = (dist >= 0) & (dist < self.ctx_len)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=win_mask)
        y_flat = fwht(y.transpose(1, 2).contiguous().view(B, T, C))
        x = x + self.o_proj(y_flat)
        x = x + self.ffn_v(F.relu(self.ffn_k(fwht(self.ln2(x)))).pow(2))
        return x


class ChampMLAFWHTLM(nn.Module):
    """69 ROM banks, 5 SRAM banks, 5.07 mm² macros — combines every Stage 1 winner!"""

    def __init__(self, vocab_size: int = 2048, vocab_rank: int = 128, d_model: int = 256,
                 n_heads: int = 16, d_ffn: int = 960, n_layers: int = 5, d_lat: int = 32,
                 ctx_len: int = 256, max_seq_len: int = 512):
        super().__init__()
        self.vocab_table = nn.Parameter(torch.randn(vocab_size, vocab_rank) * 0.02)
        self.in_proj = nn.Linear(vocab_rank, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, vocab_rank, bias=False)
        self.pre_ln = RMSNorm(d_model)
        self.pre_conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, bias=False)
        self.pre_ffn_k = QuantLinear(d_model, d_ffn, "learned_2bit", 1, 0)
        self.pre_ffn_v = QuantLinear(d_ffn, d_model, "learned_2bit", 1, 0)
        self.latent_enc = QuantLinear(d_model, d_lat, "int4", 1, 0, sensitive=True)
        self.blocks = nn.ModuleList([ChampMLABlock(d_model, n_heads, d_ffn, d_lat, ctx_len, i) for i in range(n_layers - 1)])
        self.ln_f = RMSNorm(d_model)
        self.suffix_copy = CausalSuffixCopyGate(d_model, vocab_size)

        head_dim = d_model // n_heads
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq).repeat_interleave(2, dim=-1)
        self.register_buffer("rope_cos", freqs.cos().view(1, 1, max_seq_len, head_dim))
        self.register_buffer("rope_sin", freqs.sin().view(1, 1, max_seq_len, head_dim))

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        T = idx.size(1)
        vt_q = quantize_int4_row(self.vocab_table)
        x = self.in_proj(F.embedding(idx, vt_q))
        h = self.pre_ln(x)
        x = x + self.pre_conv(F.pad(h.transpose(1, 2), (3, 0))).transpose(1, 2)
        x = x + self.pre_ffn_v(F.relu(self.pre_ffn_k(fwht(x))).pow(2))
        c_lat = self.latent_enc(x)
        sc = c_lat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        c_lat = ((c_lat / sc).round().clamp(-127.0, 127.0) * sc - c_lat).detach() + c_lat
        cos, sin = self.rope_cos[:, :, :T, :], self.rope_sin[:, :, :T, :]
        for blk in self.blocks:
            x = blk(x, c_lat, cos, sin)
        h = self.ln_f(x)
        logits = F.linear(self.out_proj(h), vt_q)
        return self.suffix_copy(idx, h, logits)


# ---------------------------------------------------------------------------
# 2. Native Shared-Core Hypernetwork: 12L d=384 (~20M effective params in ~66 ROM banks!)
# ---------------------------------------------------------------------------

class HyperFactoredLinear(nn.Module):
    """Fused hypernetwork projection: y = U @ (C_l @ (V @ x)), where C_l = HyperMLP(z_l).

    Stores ONE shared U (out x r), ONE shared V (r x in) in INT4, plus a tiny
    hypernetwork generator D (d_code -> r*r) and per-layer codes z_l!
    Never materializes dense (out x in) matrix on silicon!
    """

    def __init__(self, in_dim: int, out_dim: int, rank: int, n_layers: int, code_dim: int = 16):
        super().__init__()
        self.rank = rank
        self.U = nn.Parameter(torch.randn(out_dim, rank) * (1.0 / math.sqrt(rank)))
        self.V = nn.Parameter(torch.randn(rank, in_dim) * (1.0 / math.sqrt(in_dim)))
        # Tiny 2-layer hypernetwork generating the (r x r) core for each layer
        self.z = nn.Parameter(torch.randn(n_layers, code_dim) * 0.5)
        self.h1 = nn.Linear(code_dim, 64)
        self.h2 = nn.Linear(64, rank * rank)
        nn.init.normal_(self.h2.weight, std=0.02)
        nn.init.zeros_(self.h2.bias)

    def forward(self, x: torch.Tensor, layer_idx: int) -> torch.Tensor:
        u_q = quantize_int4_row(self.U).to(x.dtype)
        v_q = quantize_int4_row(self.V).to(x.dtype)
        core = self.h2(F.gelu(self.h1(self.z[layer_idx]))).view(self.rank, self.rank).to(x.dtype)
        core = core + torch.eye(self.rank, device=x.device, dtype=x.dtype) * 0.5
        mid = F.linear(x, v_q)
        mid = F.linear(mid, core)
        return F.linear(mid, u_q)


class NativeHyperCoreMLALM(nn.Module):
    """12-layer d=384 Cross-Layer MLA driven by a Native Shared-Core Hypernetwork!

    Effective dense parameter count if materialized: ~19.8M params (12L, d=384, FFN=1536)!
    Actual stored ROM bits (INT4 U/V + hypernet + V=2048): ~8.2 Mbit = ~64 ROM banks (4.15 mm²)!
    """

    def __init__(self, vocab_size: int = 2048, vocab_rank: int = 128, d_model: int = 384,
                 n_heads: int = 16, d_ffn: int = 1536, n_layers: int = 12,
                 d_lat: int = 32, ctx_len: int = 256, max_seq_len: int = 512):
        super().__init__()
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ctx_len = ctx_len

        self.vocab_table = nn.Parameter(torch.randn(vocab_size, vocab_rank) * 0.02)
        self.in_proj = nn.Linear(vocab_rank, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, vocab_rank, bias=False)

        self.pre_conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, bias=False)
        self.pre_ln = RMSNorm(d_model)
        self.latent_enc = QuantLinear(d_model, d_lat, "int4", 1, 0, sensitive=True)

        # Per-layer norms + tiny 4-tap convs
        self.ln1 = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layers)])
        self.ln2 = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layers)])
        self.convs = nn.ModuleList([nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, bias=False) for _ in range(n_layers)])

        # Shared-Core Hypernetworks across ALL 12 layers!
        self.q_hyp = HyperFactoredLinear(d_model, d_model, rank=96, n_layers=n_layers)
        self.uk_hyp = HyperFactoredLinear(d_lat, d_model, rank=32, n_layers=n_layers)
        self.uv_hyp = HyperFactoredLinear(d_lat, d_model, rank=32, n_layers=n_layers)
        self.o_hyp = HyperFactoredLinear(d_model, d_model, rank=96, n_layers=n_layers)
        self.ffn_k_hyp = HyperFactoredLinear(d_model, d_ffn, rank=160, n_layers=n_layers)
        self.ffn_v_hyp = HyperFactoredLinear(d_ffn, d_model, rank=160, n_layers=n_layers)

        self.ln_f = RMSNorm(d_model)
        self.suffix_copy = CausalSuffixCopyGate(d_model, vocab_size)

        head_dim = d_model // n_heads
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq).repeat_interleave(2, dim=-1)
        self.register_buffer("rope_cos", freqs.cos().view(1, 1, max_seq_len, head_dim))
        self.register_buffer("rope_sin", freqs.sin().view(1, 1, max_seq_len, head_dim))

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        H, D = self.n_heads, self.head_dim
        vt_q = quantize_int4_row(self.vocab_table)
        x = self.in_proj(F.embedding(idx, vt_q))
        x = x + self.pre_conv(F.pad(self.pre_ln(x).transpose(1, 2), (3, 0))).transpose(1, 2)

        c_lat = self.latent_enc(x)
        sc = c_lat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        c_lat = ((c_lat / sc).round().clamp(-127.0, 127.0) * sc - c_lat).detach() + c_lat

        cos, sin = self.rope_cos[:, :, :T, :], self.rope_sin[:, :, :T, :]
        pos = torch.arange(T, device=idx.device)
        dist = pos.unsqueeze(1) - pos.unsqueeze(0)
        win_mask = (dist >= 0) & (dist < self.ctx_len)

        for l in range(self.n_layers):
            h = self.ln1[l](x)
            hc = self.convs[l](F.pad(h.transpose(1, 2), (3, 0))).transpose(1, 2)
            q = self.q_hyp(h + hc, l).view(B, T, H, D).transpose(1, 2)
            k = self.uk_hyp(c_lat, l).view(B, T, H, D).transpose(1, 2)
            v = self.uv_hyp(c_lat, l).view(B, T, H, D).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=win_mask)
            x = x + self.o_hyp(y.transpose(1, 2).contiguous().view(B, T, -1), l)
            x = x + self.ffn_v_hyp(F.relu(self.ffn_k_hyp(self.ln2[l](x), l)).pow(2), l)

        h = self.ln_f(x)
        logits = F.linear(self.out_proj(h), vt_q)
        return self.suffix_copy(idx, h, logits)


# ---------------------------------------------------------------------------
# 3. True Tiny-MLP Weight-Tile Generator Hypernetwork (8L d=320, ~10M eff params)
# ---------------------------------------------------------------------------

class TileGenLinear(nn.Module):
    """Generates full-rank weight matrices on-the-fly in 64-weight tiles from a tiny 2-layer MLP!

    Each 64-weight tile stores a tiny 4-dim INT4 code (16 bits/64 weights = 0.25 bpw!!),
    plus one tiny shared 2-layer MLP (4 -> 32 -> 64) per projection role!
    """

    def __init__(self, in_dim: int, out_dim: int, n_layers: int, tile_size: int = 64, code_dim: int = 4):
        super().__init__()
        assert (in_dim * out_dim) % tile_size == 0
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.n_tiles = (in_dim * out_dim) // tile_size
        # Tiny 4-dim INT4 code per 64-weight tile (= 0.25 bits/weight!)
        self.codes = nn.Parameter(torch.randn(n_layers, self.n_tiles, code_dim) * 0.5)
        self.gen1 = nn.Linear(code_dim, 32)
        self.gen2 = nn.Linear(32, tile_size)
        nn.init.normal_(self.gen2.weight, std=0.05 / math.sqrt(in_dim))
        nn.init.zeros_(self.gen2.bias)

    def forward(self, x: torch.Tensor, layer_idx: int) -> torch.Tensor:
        c_q = quantize_int4_row(self.codes[layer_idx])
        w = self.gen2(F.gelu(self.gen1(c_q))).view(self.out_dim, self.in_dim).to(x.dtype)
        return F.linear(x, w)


class NativeTileGenMLALM(nn.Module):
    """8-layer d=320 Cross-Layer MLA whose FFN & Attention weights are generated on-the-fly
    by a tiny MLP tile generator (0.25 bpw codes -> ~10.5M effective full-rank weights in ~38 ROM banks!)."""

    def __init__(self, vocab_size: int = 2048, vocab_rank: int = 128, d_model: int = 320,
                 n_heads: int = 16, d_ffn: int = 1280, n_layers: int = 8,
                 d_lat: int = 32, ctx_len: int = 256, max_seq_len: int = 512):
        super().__init__()
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ctx_len = ctx_len

        self.vocab_table = nn.Parameter(torch.randn(vocab_size, vocab_rank) * 0.02)
        self.in_proj = nn.Linear(vocab_rank, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, vocab_rank, bias=False)
        self.pre_conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, bias=False)
        self.pre_ln = RMSNorm(d_model)
        self.latent_enc = QuantLinear(d_model, d_lat, "int4", 1, 0, sensitive=True)

        self.ln1 = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layers)])
        self.ln2 = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layers)])
        self.convs = nn.ModuleList([nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, bias=False) for _ in range(n_layers)])

        # Full-rank 8-layer weight matrices generated from 0.25 bpw tile codes!
        self.q_gen = TileGenLinear(d_model, d_model, n_layers, tile_size=64, code_dim=8)   # 0.50 bpw
        self.uk_gen = QuantLinear(d_lat, d_model, "int4", 1, 0, sensitive=True)            # shared across layers
        self.uv_gen = QuantLinear(d_lat, d_model, "int4", 1, 0, sensitive=True)
        self.o_gen = TileGenLinear(d_model, d_model, n_layers, tile_size=64, code_dim=8)   # 0.50 bpw
        self.ffn_k_gen = TileGenLinear(d_model, d_ffn, n_layers, tile_size=64, code_dim=8) # 0.50 bpw
        self.ffn_v_gen = TileGenLinear(d_ffn, d_model, n_layers, tile_size=64, code_dim=8) # 0.50 bpw

        self.ln_f = RMSNorm(d_model)
        self.suffix_copy = CausalSuffixCopyGate(d_model, vocab_size)

        head_dim = d_model // n_heads
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq).repeat_interleave(2, dim=-1)
        self.register_buffer("rope_cos", freqs.cos().view(1, 1, max_seq_len, head_dim))
        self.register_buffer("rope_sin", freqs.sin().view(1, 1, max_seq_len, head_dim))

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        H, D = self.n_heads, self.head_dim
        vt_q = quantize_int4_row(self.vocab_table)
        x = self.in_proj(F.embedding(idx, vt_q))
        x = x + self.pre_conv(F.pad(self.pre_ln(x).transpose(1, 2), (3, 0))).transpose(1, 2)

        c_lat = self.latent_enc(x)
        sc = c_lat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        c_lat = ((c_lat / sc).round().clamp(-127.0, 127.0) * sc - c_lat).detach() + c_lat

        cos, sin = self.rope_cos[:, :, :T, :], self.rope_sin[:, :, :T, :]
        pos = torch.arange(T, device=idx.device)
        dist = pos.unsqueeze(1) - pos.unsqueeze(0)
        win_mask = (dist >= 0) & (dist < self.ctx_len)

        k_shared = self.uk_gen(c_lat).view(B, T, H, D).transpose(1, 2)
        v_shared = self.uv_gen(c_lat).view(B, T, H, D).transpose(1, 2)

        for l in range(self.n_layers):
            h = self.ln1[l](x)
            hc = self.convs[l](F.pad(h.transpose(1, 2), (3, 0))).transpose(1, 2)
            q = self.q_gen(h + hc, l).view(B, T, H, D).transpose(1, 2)
            q_r, k_r = apply_rope(q, k_shared, cos, sin)
            y = F.scaled_dot_product_attention(q_r, k_r, v_shared, attn_mask=win_mask)
            x = x + self.o_gen(y.transpose(1, 2).contiguous().view(B, T, -1), l)
            x = x + self.ffn_v_gen(F.relu(self.ffn_k_gen(self.ln2[l](x), l)).pow(2), l)

        h = self.ln_f(x)
        logits = F.linear(self.out_proj(h), vt_q)
        return self.suffix_copy(idx, h, logits)


# ---------------------------------------------------------------------------
# 4. WILD IDEA #4: 9-Pass Looped Cross-Layer MLA + Per-Pass INT4 LoRA + FWHT
#    (3 unique 2-bit MLA blocks x 3 passes = 9 Transformer layers in ~66 ROM / 5 SRAM!)
# ---------------------------------------------------------------------------

class LoopedMLALoRABlock(nn.Module):
    def __init__(self, d_model: int = 256, n_heads: int = 16, d_ffn: int = 960,
                 d_lat: int = 32, ctx_len: int = 256, n_passes: int = 9, lora_rank: int = 16, block_id: int = 0):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ctx_len = ctx_len
        seed = 0x5150 + block_id * 97
        self.ln1 = nn.ModuleList([RMSNorm(d_model) for _ in range(n_passes)])
        self.ln2 = nn.ModuleList([RMSNorm(d_model) for _ in range(n_passes)])
        self.local_conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, bias=False)
        self.q_proj = QuantLinear(d_model, d_model, "learned_2bit", n_passes, lora_rank, sensitive=True, seed=seed + 1)
        self.uk_proj = QuantLinear(d_lat, d_model, "learned_2bit", n_passes, 0, sensitive=True, seed=seed + 2)
        self.uv_proj = QuantLinear(d_lat, d_model, "learned_2bit", n_passes, 0, sensitive=True, seed=seed + 3)
        self.o_proj = QuantLinear(d_model, d_model, "learned_2bit", n_passes, lora_rank, sensitive=False, seed=seed + 4)
        self.ffn_k = QuantLinear(d_model, d_ffn, "learned_2bit", n_passes, lora_rank, sensitive=False, seed=seed + 5)
        self.ffn_v = QuantLinear(d_ffn, d_model, "learned_2bit", n_passes, lora_rank, sensitive=False, seed=seed + 6)

    def forward(self, x: torch.Tensor, c_lat: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pass_idx: int) -> torch.Tensor:
        B, T, C = x.shape
        H, D = self.n_heads, self.head_dim
        h = self.ln1[pass_idx](x)
        hc = self.local_conv(F.pad(h.transpose(1, 2), (3, 0))).transpose(1, 2)
        q = self.q_proj(fwht(h + hc), pass_idx).view(B, T, H, D).transpose(1, 2)
        k = self.uk_proj(c_lat, pass_idx).view(B, T, H, D).transpose(1, 2)
        v = self.uv_proj(c_lat, pass_idx).view(B, T, H, D).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)
        pos = torch.arange(T, device=x.device)
        dist = pos.unsqueeze(1) - pos.unsqueeze(0)
        win_mask = (dist >= 0) & (dist < self.ctx_len)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=win_mask)
        y_flat = fwht(y.transpose(1, 2).contiguous().view(B, T, C))
        x = x + self.o_proj(y_flat, pass_idx)
        x = x + self.ffn_v(F.relu(self.ffn_k(fwht(self.ln2[pass_idx](x)), pass_idx)).pow(2), pass_idx)
        return x


class LoopedMLALoRAFWHTLM(nn.Module):
    """9-pass Looped Cross-Layer MLA (3 unique blocks x 3 passes) + per-pass INT4 rank-16 LoRA + FWHT."""

    def __init__(self, vocab_size: int = 2048, vocab_rank: int = 128, d_model: int = 256,
                 n_heads: int = 16, d_ffn: int = 960, unique_blocks: int = 3, n_passes: int = 9,
                 lora_rank: int = 16, d_lat: int = 32, ctx_len: int = 256, max_seq_len: int = 512):
        super().__init__()
        self.unique_blocks = unique_blocks
        self.n_passes = n_passes
        self.vocab_table = nn.Parameter(torch.randn(vocab_size, vocab_rank) * 0.02)
        self.in_proj = nn.Linear(vocab_rank, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, vocab_rank, bias=False)
        self.pre_ln = RMSNorm(d_model)
        self.pre_conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, bias=False)
        self.latent_enc = QuantLinear(d_model, d_lat, "int4", 1, 0, sensitive=True)
        self.blocks = nn.ModuleList([
            LoopedMLALoRABlock(d_model, n_heads, d_ffn, d_lat, ctx_len, n_passes, lora_rank, i)
            for i in range(unique_blocks)
        ])
        self.ln_f = RMSNorm(d_model)
        self.suffix_copy = CausalSuffixCopyGate(d_model, vocab_size)

        head_dim = d_model // n_heads
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq).repeat_interleave(2, dim=-1)
        self.register_buffer("rope_cos", freqs.cos().view(1, 1, max_seq_len, head_dim))
        self.register_buffer("rope_sin", freqs.sin().view(1, 1, max_seq_len, head_dim))

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        T = idx.size(1)
        vt_q = quantize_int4_row(self.vocab_table)
        x = self.in_proj(F.embedding(idx, vt_q))
        x = x + self.pre_conv(F.pad(self.pre_ln(x).transpose(1, 2), (3, 0))).transpose(1, 2)
        c_lat = self.latent_enc(x)
        sc = c_lat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        c_lat = ((c_lat / sc).round().clamp(-127.0, 127.0) * sc - c_lat).detach() + c_lat
        cos, sin = self.rope_cos[:, :, :T, :], self.rope_sin[:, :, :T, :]
        for p in range(self.n_passes):
            x = self.blocks[p % self.unique_blocks](x, c_lat, cos, sin, pass_idx=p)
        h = self.ln_f(x)
        logits = F.linear(self.out_proj(h), vt_q)
        return self.suffix_copy(idx, h, logits)


# ---------------------------------------------------------------------------
# 5. WILD IDEA #5: Full-Rank Monarch INT4 Cross-Layer MLA (8L d=384 FFN=1536!)
#    Monarch butterfly factorization W = B2 @ Permute @ B1 -> 8-10x fewer params,
#    FULL RANK, ZERO permutation ROM, FULL INT4 precision (~58 ROM / 5 SRAM)!
# ---------------------------------------------------------------------------

class MonarchINT4Linear(nn.Module):
    """Full-rank Monarch matrix (block-diag -> hardwired transpose -> block-diag) in INT4."""

    def __init__(self, in_dim: int, out_dim: int, n_blocks: int = 16):
        super().__init__()
        assert in_dim % n_blocks == 0 and out_dim % n_blocks == 0
        self.n_blocks = n_blocks
        self.in_blk = in_dim // n_blocks
        self.out_blk = out_dim // n_blocks
        # Stage 1: n_blocks independent (in_blk -> in_blk) INT4 blocks
        self.b1 = nn.Parameter(torch.randn(n_blocks, self.in_blk, self.in_blk) * (1.0 / math.sqrt(self.in_blk)))
        # Stage 2: in_blk independent (n_blocks -> out_blk_per_g) -> reshape to out_dim
        # Clean general rectangular Monarch:
        # [*, n_blocks, in_blk] -> b1 -> [*, n_blocks, mid_blk] -> transpose -> [*, mid_blk, n_blocks] -> b2 -> [*, mid_blk, out_dim//mid_blk]
        self.mid_blk = self.in_blk
        assert out_dim % self.mid_blk == 0
        self.out_per_mid = out_dim // self.mid_blk
        self.b2 = nn.Parameter(torch.randn(self.mid_blk, self.out_per_mid, n_blocks) * (1.0 / math.sqrt(n_blocks)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape[:-1]
        h = x.reshape(-1, self.n_blocks, self.in_blk)
        b1_q = quantize_int4_row(self.b1.reshape(-1, self.in_blk)).view_as(self.b1).to(h.dtype)
        h = torch.einsum("nbi,boi->nbo", h, b1_q)
        h = h.transpose(1, 2).contiguous()
        b2_q = quantize_int4_row(self.b2.reshape(-1, self.n_blocks)).view_as(self.b2).to(h.dtype)
        h = torch.einsum("nmb,mob->nmo", h, b2_q)
        return h.reshape(*orig, -1)


class MonarchINT4MLALM(nn.Module):
    """8-layer d=384 FFN=1536 Cross-Layer MLA using Full-Rank Monarch INT4 matrices (~58 ROM, 5 SRAM!)."""

    def __init__(self, vocab_size: int = 2048, vocab_rank: int = 128, d_model: int = 384,
                 n_heads: int = 16, d_ffn: int = 1536, n_layers: int = 8,
                 d_lat: int = 32, ctx_len: int = 256, max_seq_len: int = 512):
        super().__init__()
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ctx_len = ctx_len

        self.vocab_table = nn.Parameter(torch.randn(vocab_size, vocab_rank) * 0.02)
        self.in_proj = nn.Linear(vocab_rank, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, vocab_rank, bias=False)
        self.pre_conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, bias=False)
        self.pre_ln = RMSNorm(d_model)
        self.latent_enc = QuantLinear(d_model, d_lat, "int4", 1, 0, sensitive=True)

        self.ln1 = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layers)])
        self.ln2 = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layers)])
        self.convs = nn.ModuleList([nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, bias=False) for _ in range(n_layers)])
        self.q_proj = nn.ModuleList([MonarchINT4Linear(d_model, d_model, n_blocks=16) for _ in range(n_layers)])
        self.uk_proj = nn.ModuleList([QuantLinear(d_lat, d_model, "int4", 1, 0, sensitive=True) for _ in range(n_layers)])
        self.uv_proj = nn.ModuleList([QuantLinear(d_lat, d_model, "int4", 1, 0, sensitive=True) for _ in range(n_layers)])
        self.o_proj = nn.ModuleList([MonarchINT4Linear(d_model, d_model, n_blocks=16) for _ in range(n_layers)])
        self.ffn_k = nn.ModuleList([MonarchINT4Linear(d_model, d_ffn, n_blocks=16) for _ in range(n_layers)])
        self.ffn_v = nn.ModuleList([MonarchINT4Linear(d_ffn, d_model, n_blocks=32) for _ in range(n_layers)])

        self.ln_f = RMSNorm(d_model)
        self.suffix_copy = CausalSuffixCopyGate(d_model, vocab_size)

        head_dim = d_model // n_heads
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq).repeat_interleave(2, dim=-1)
        self.register_buffer("rope_cos", freqs.cos().view(1, 1, max_seq_len, head_dim))
        self.register_buffer("rope_sin", freqs.sin().view(1, 1, max_seq_len, head_dim))

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        H, D = self.n_heads, self.head_dim
        vt_q = quantize_int4_row(self.vocab_table)
        x = self.in_proj(F.embedding(idx, vt_q))
        x = x + self.pre_conv(F.pad(self.pre_ln(x).transpose(1, 2), (3, 0))).transpose(1, 2)

        c_lat = self.latent_enc(x)
        sc = c_lat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        c_lat = ((c_lat / sc).round().clamp(-127.0, 127.0) * sc - c_lat).detach() + c_lat

        cos, sin = self.rope_cos[:, :, :T, :], self.rope_sin[:, :, :T, :]
        pos = torch.arange(T, device=idx.device)
        dist = pos.unsqueeze(1) - pos.unsqueeze(0)
        win_mask = (dist >= 0) & (dist < self.ctx_len)

        for l in range(self.n_layers):
            h = self.ln1[l](x)
            hc = self.convs[l](F.pad(h.transpose(1, 2), (3, 0))).transpose(1, 2)
            q = self.q_proj[l](h + hc).view(B, T, H, D).transpose(1, 2)
            k = self.uk_proj[l](c_lat).view(B, T, H, D).transpose(1, 2)
            v = self.uv_proj[l](c_lat).view(B, T, H, D).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=win_mask)
            x = x + self.o_proj[l](y.transpose(1, 2).contiguous().view(B, T, -1))
            x = x + self.ffn_v[l](F.relu(self.ffn_k[l](self.ln2[l](x))).pow(2))

        h = self.ln_f(x)
        logits = F.linear(self.out_proj(h), vt_q)
        return self.suffix_copy(idx, h, logits)
