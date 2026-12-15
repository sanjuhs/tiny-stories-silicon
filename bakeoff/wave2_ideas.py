"""Wave 2 Out-of-the-Box Compression Architectures for Goal A (<= 0.40 BPB in <= 72 ROM banks).

Three genuinely new software-to-hardware compression ideas never tested in W1-W17:
  1. FWHT (Fast Walsh-Hadamard Transform, 0 ROM bits!) + 2-bit Cross-Layer MLA:
     Spreads outlier energy before 2-bit quantization (QuIP#/QuaRot style).
  2. Shared-Basis INT4 FFN + Per-Layer Neuron Gating + Cross-Layer MLA:
     Stores ONE wide 2048-neuron INT4 FFN (32 ROM banks, zero ternary/2-bit tax!)
     and lets each of 6 layers modulate/select neurons via a tiny 2048-dim INT8 gate (<1 ROM bank).
  3. Sub-Word V=1024 + Shared-Basis INT4 FFN + Cross-Layer MLA (2 SRAM banks).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import RMSNorm, apply_rope, CausalSuffixCopyGate
from quant_codecs import QuantLinear, quantize_int4_row


def fwht(x: torch.Tensor) -> torch.Tensor:
    """Normalized Fast Walsh-Hadamard Transform along the last dim (power-of-2, 0 ROM bits!)."""
    orig_shape = x.shape
    n = orig_shape[-1]
    assert (n & (n - 1)) == 0, f"FWHT requires power-of-2 dim, got {n}"
    h = x.reshape(-1, n)
    step = 1
    while step < n:
        h = h.view(-1, n // (2 * step), 2, step)
        a, b = h[:, :, 0, :], h[:, :, 1, :]
        h = torch.stack((a + b, a - b), dim=2).reshape(-1, n)
        step *= 2
    return (h / math.sqrt(n)).reshape(orig_shape)


class SharedBasisINT4FFN(nn.Module):
    """ONE shared wide INT4 FFN (d -> 2048 -> d, ~32 ROM banks) with per-layer neuron gates.

    Gives every layer INT4 precision (avoiding ternary's +0.047 BPB structural tax!)
    while cutting FFN ROM by >2.3x vs 6 separate FFNs.
    """

    def __init__(self, d_model: int = 256, d_basis: int = 2048, n_layers: int = 6):
        super().__init__()
        self.w_up = nn.Linear(d_model, d_basis, bias=False)
        self.w_down = nn.Linear(d_basis, d_model, bias=False)
        # Per-layer learned neuron gates & biases (tiny INT8 vectors: 6 * 2048 * 8b = 98 Kbit < 1 ROM bank!)
        self.layer_gate = nn.Parameter(torch.ones(n_layers, 1, 1, d_basis) + torch.randn(n_layers, 1, 1, d_basis) * 0.15)
        self.layer_bias = nn.Parameter(torch.zeros(n_layers, 1, 1, d_basis))

    def forward(self, x: torch.Tensor, layer_idx: int) -> torch.Tensor:
        wu = quantize_int4_row(self.w_up.weight)
        wd = quantize_int4_row(self.w_down.weight)
        h = F.linear(x, wu) * self.layer_gate[layer_idx] + self.layer_bias[layer_idx]
        h = F.relu(h).pow(2)
        return F.linear(h, wd)


class Wave2MLABasisBlock(nn.Module):
    """Cross-Layer MLA attention (INT4 or FWHT+2bit) + Shared-Basis INT4 FFN."""

    def __init__(self, d_model: int, n_heads: int, d_lat: int, ctx_len: int, attn_codec: str, use_fwht: bool):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ctx_len = ctx_len
        self.use_fwht = use_fwht
        self.ln1 = RMSNorm(d_model)
        self.ln2 = RMSNorm(d_model)
        self.local_conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, bias=False)
        self.q_proj = QuantLinear(d_model, d_model, attn_codec, 1, 0, sensitive=True)
        self.uk_proj = QuantLinear(d_lat, d_model, attn_codec, 1, 0, sensitive=True)
        self.uv_proj = QuantLinear(d_lat, d_model, attn_codec, 1, 0, sensitive=True)
        self.o_proj = QuantLinear(d_model, d_model, attn_codec, 1, 0, sensitive=False)

    def forward(self, x: torch.Tensor, c_lat: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                shared_ffn: SharedBasisINT4FFN, layer_idx: int) -> torch.Tensor:
        B, T, C = x.shape
        H, D = self.n_heads, self.head_dim
        h = self.ln1(x)
        hc = self.local_conv(F.pad(h.transpose(1, 2), (3, 0))).transpose(1, 2)
        inp = fwht(h + hc) if self.use_fwht else (h + hc)
        q = self.q_proj(inp).view(B, T, H, D).transpose(1, 2)
        k = self.uk_proj(c_lat).view(B, T, H, D).transpose(1, 2)
        v = self.uv_proj(c_lat).view(B, T, H, D).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)

        pos = torch.arange(T, device=x.device)
        dist = pos.unsqueeze(1) - pos.unsqueeze(0)
        win_mask = (dist >= 0) & (dist < self.ctx_len)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=win_mask)
        y_flat = y.transpose(1, 2).contiguous().view(B, T, C)
        if self.use_fwht:
            y_flat = fwht(y_flat)
        x = x + self.o_proj(y_flat)
        x = x + shared_ffn(self.ln2(x), layer_idx)
        return x


class Wave2SharedBasisMLALM(nn.Module):
    """6-layer Cross-Layer MLA + Shared 2048-wide INT4 FFN Basis (~62 ROM banks, 5 SRAM banks!).

    ROM budget check (V=2048, d=256, d_basis=2048, 6 layers, d_lat=32):
      - Vocab (2048x128 INT4 + split INT8 proj + text): ~1.80 Mbit (14 banks)
      - Shared INT4 FFN (256x2048x2 INT4 + 6x2048 INT8 gates): ~4.35 Mbit (34 banks)
      - 6 MLA attention layers (learned_2bit Q/UK/UV/O): ~1.75 Mbit (14 banks)
      - Total: ~7.90 Mbit = ~62 ROM banks (4.02 mm²) + 5 SRAM banks (0.59 mm²) = 4.62 mm² macros!
        Leaves 5.38 mm² FREE for logic, routing, PDN!
    """

    def __init__(
        self,
        vocab_size: int = 2048,
        vocab_rank: int = 128,
        d_model: int = 256,
        n_heads: int = 16,
        d_basis: int = 2048,
        n_layers: int = 6,
        d_lat: int = 32,
        ctx_len: int = 256,
        attn_codec: str = "learned_2bit",
        use_fwht: bool = True,
        use_suffix_copy: bool = True,
        max_seq_len: int = 512,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.vocab_table = nn.Parameter(torch.randn(vocab_size, vocab_rank) * 0.02)
        self.in_proj = nn.Linear(vocab_rank, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, vocab_rank, bias=False)

        self.pre_conv = nn.Conv1d(d_model, d_model, kernel_size=4, groups=d_model, bias=False)
        self.pre_ln = RMSNorm(d_model)
        self.latent_enc = QuantLinear(d_model, d_lat, "int4", 1, 0, sensitive=True)

        self.shared_ffn = SharedBasisINT4FFN(d_model=d_model, d_basis=d_basis, n_layers=n_layers)
        self.blocks = nn.ModuleList([
            Wave2MLABasisBlock(d_model, n_heads, d_lat, ctx_len, attn_codec, use_fwht)
            for _ in range(n_layers)
        ])
        self.ln_f = RMSNorm(d_model)
        self.suffix_copy = CausalSuffixCopyGate(d_model, vocab_size) if use_suffix_copy else None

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
        # Lightweight pre-conv before extracting shared 32-dim INT8 latent KV
        x = x + self.pre_conv(F.pad(self.pre_ln(x).transpose(1, 2), (3, 0))).transpose(1, 2)
        c_lat = self.latent_enc(x)
        sc = c_lat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        c_lat = ((c_lat / sc).round().clamp(-127.0, 127.0) * sc - c_lat).detach() + c_lat

        cos, sin = self.rope_cos[:, :, :T, :], self.rope_sin[:, :, :T, :]
        for i, blk in enumerate(self.blocks):
            x = blk(x, c_lat, cos, sin, self.shared_ffn, i)

        h = self.ln_f(x)
        logits = F.linear(self.out_proj(h), vt_q)
        if self.suffix_copy is not None:
            logits = self.suffix_copy(idx, h, logits)
        return logits
