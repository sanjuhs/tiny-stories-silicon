"""Hardware-faithful weight codecs for Stage 1 Equal-ROM-Budget Bakeoff.

All codecs use Straight-Through Estimators (STE) during training and map 1-to-1
to fixed-width x32 ROM bursts (zero Huffman decoding!).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _ste_round(x: torch.Tensor) -> torch.Tensor:
    return (x.round() - x).detach() + x


def quantize_int4_row(w: torch.Tensor) -> torch.Tensor:
    """Symmetric per-row INT4 in [-7, +7] with FP16 scale."""
    scale = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 7.0
    q = _ste_round((w / scale).clamp(-7.0, 7.0))
    return q * scale


def quantize_ternary_twn_row(w: torch.Tensor) -> torch.Tensor:
    """Ternary Weight Network (TWN) per-row {-1, 0, +1} with threshold 0.7 * E[|w|]."""
    delta = 0.7 * w.abs().mean(dim=-1, keepdim=True).clamp(min=1e-6)
    mask = (w.abs() > delta).to(w.dtype)
    # Optimal positive scale alpha = mean(|w| where |w| > delta)
    denom = mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
    alpha = (w.abs() * mask).sum(dim=-1, keepdim=True) / denom
    q = torch.sign(w) * mask
    w_q = q * alpha
    return (w_q - w).detach() + w


class Learned2BitLinear(nn.Module):
    """2-bit non-uniform learned centroids (4 levels per row, fixed 2.0 bpw).

    Never tested in W8/W14/W15! Each row learns 4 ordered centroids initialized
    from a Gaussian quantizer [-1.5, -0.45, +0.45, +1.5] * std.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        # Shared base 4-level normalized centroids (learned) + per-row scale
        self.centroids = nn.Parameter(torch.tensor([-1.51, -0.45, 0.45, 1.51]))

    def quant_weight(self) -> torch.Tensor:
        w = self.weight
        scale = w.std(dim=-1, keepdim=True).clamp(min=1e-5)
        w_norm = w / scale
        # Nearest centroid assignment with STE
        c = self.centroids.view(1, 1, 4)
        dists = (w_norm.unsqueeze(-1) - c).abs()
        idx = dists.argmin(dim=-1)
        q_norm = self.centroids[idx]
        w_q = q_norm * scale
        # STE passes grad to both w and centroids
        return w + (w_q - w).detach() + (q_norm * scale.detach() - (q_norm * scale.detach()).detach())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.quant_weight(), self.bias)


class LearnedVQLinear(nn.Module):
    """2.0 bpw Learned Vector Quantization: 256-entry x 4-dim codebook (1 KiB ROM).

    Every group of 4 weights stores a single 8-bit selector into a learned 256x4
    codebook trained with STE + commitment loss.
    """

    def __init__(self, in_features: int, out_features: int, group_size: int = 4, n_codes: int = 256, bias: bool = False):
        super().__init__()
        assert in_features % group_size == 0
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.n_codes = n_codes
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        # Codebook lives in unit-RMS space; per-row scale restores magnitude
        self.codebook = nn.Parameter(torch.randn(n_codes, group_size) * 0.7)

    def quant_weight(self) -> torch.Tensor:
        w = self.weight
        scale = w.std(dim=-1, keepdim=True).clamp(min=1e-5)
        w_norm = (w / scale).view(-1, self.group_size)  # [N_groups, G]
        # Squared L2 distance to codebook: ||x||^2 + ||c||^2 - 2 x.c
        c = self.codebook  # [K, G]
        dists = (
            w_norm.pow(2).sum(dim=-1, keepdim=True)
            + c.pow(2).sum(dim=-1).unsqueeze(0)
            - 2.0 * (w_norm @ c.t())
        )
        idx = dists.argmin(dim=-1)
        q_norm = c[idx].view_as(w)
        w_q = q_norm * scale
        # Straight-through to w, direct grad to selected codebook entries
        return w + (w_q - w).detach() + (w_q - w_q.detach()) * 0.25

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.quant_weight(), self.bias)


def build_galois_lfsr_codebook(n_codes: int = 256, group_size: int = 8, seed: int = 0xACE1) -> torch.Tensor:
    """Deterministic 16-bit Galois LFSR generating 256 x 8-trit codebook (1.0 bpw).

    Matches the hardware boot-generated Galois initializer in RTL-HANDOFF.md.
    """
    state = seed & 0xFFFF
    if state == 0:
        state = 0xACE1
    poly = 0xB400  # maximal-length 16-bit Galois LFSR
    rows = []
    for _ in range(n_codes):
        vec = []
        for _ in range(group_size):
            # Step twice to get 2 bits -> map {00:-1, 01:0, 10:0, 11:+1}
            bits = 0
            for _ in range(2):
                lsb = state & 1
                state >>= 1
                if lsb:
                    state ^= poly
                bits = (bits << 1) | lsb
            trit = -1.0 if bits == 0 else (1.0 if bits == 3 else 0.0)
            vec.append(trit)
        rows.append(vec)
    cb = torch.tensor(rows, dtype=torch.float32)
    # Normalize non-zero rows to unit RMS
    rms = cb.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-5)
    return cb / rms


class GaloisLFSRVQLinear(nn.Module):
    """1.0 bpw Fixed Galois-LFSR 256x8-trit VQ (0 codebook ROM, 8-bit selector per 8 weights)."""

    def __init__(self, in_features: int, out_features: int, seed: int = 0xACE1, bias: bool = False):
        super().__init__()
        assert in_features % 8 == 0
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.register_buffer("codebook", build_galois_lfsr_codebook(256, 8, seed=seed))

    def quant_weight(self) -> torch.Tensor:
        w = self.weight
        scale = w.std(dim=-1, keepdim=True).clamp(min=1e-5)
        w_norm = (w / scale).view(-1, 8)
        c = self.codebook.to(w.dtype)
        dists = (
            w_norm.pow(2).sum(dim=-1, keepdim=True)
            + c.pow(2).sum(dim=-1).unsqueeze(0)
            - 2.0 * (w_norm @ c.t())
        )
        idx = dists.argmin(dim=-1)
        w_q = c[idx].view_as(w) * scale
        return (w_q - w).detach() + w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.quant_weight(), self.bias)


class QuantLinear(nn.Module):
    """Unified quantized linear wrapper supporting INT4, TWN ternary, and per-pass LoRA."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        codec: str = "learned_2bit",
        n_passes: int = 1,
        lora_rank: int = 0,
        sensitive: bool = False,
        seed: int = 0xACE1,
    ):
        super().__init__()
        self.codec = codec
        self.lora_rank = lora_rank
        self.n_passes = n_passes

        # Resolve underlying base linear by codec
        effective_codec = "int4" if (codec == "mixed_twn_int4" and sensitive) else codec
        if effective_codec == "mixed_twn_int4":
            effective_codec = "ternary_5pb"
        self.effective_codec = effective_codec

        if effective_codec in ("int4", "ternary_5pb"):
            self.base = nn.Linear(in_features, out_features, bias=False)
        elif effective_codec == "learned_2bit":
            self.base = Learned2BitLinear(in_features, out_features, bias=False)
        elif effective_codec == "vq_learned_2b":
            self.base = LearnedVQLinear(in_features, out_features, group_size=4, n_codes=256, bias=False)
        elif effective_codec == "vq_lfsr_1b":
            self.base = GaloisLFSRVQLinear(in_features, out_features, seed=seed, bias=False)
        else:
            raise ValueError(f"Unknown codec: {effective_codec}")

        # Optional per-pass INT4 low-rank LoRA adapters (never tried in W8/W14/W15!)
        if lora_rank > 0:
            self.lora_A = nn.ParameterList([
                nn.Parameter(torch.randn(lora_rank, in_features) * (0.02 / math.sqrt(lora_rank)))
                for _ in range(n_passes)
            ])
            self.lora_B = nn.ParameterList([
                nn.Parameter(torch.zeros(out_features, lora_rank))
                for _ in range(n_passes)
            ])

    def forward(self, x: torch.Tensor, pass_idx: int = 0) -> torch.Tensor:
        if self.effective_codec == "int4":
            y = F.linear(x, quantize_int4_row(self.base.weight))
        elif self.effective_codec == "ternary_5pb":
            y = F.linear(x, quantize_ternary_twn_row(self.base.weight))
        else:
            y = self.base(x)

        if self.lora_rank > 0:
            a_q = quantize_int4_row(self.lora_A[pass_idx])
            b_q = quantize_int4_row(self.lora_B[pass_idx])
            y = y + F.linear(F.linear(x, a_q), b_q)
        return y
