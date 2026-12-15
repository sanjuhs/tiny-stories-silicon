"""Stage 0 (40M Transformer & RWKV Teachers) and Stage 1 (RWKV, Few-State RWKV, Cross-Layer MLA) Models.

Pure PyTorch, zero external CUDA kernels required — runs cleanly on Colab T4/L4/A100/H100.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from budget import ChipConfig
from quant_codecs import QuantLinear, quantize_int4_row


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    def _rot(x):
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)
    return q * cos + _rot(q) * sin, k * cos + _rot(k) * sin


# ---------------------------------------------------------------------------
# Stage 0 Teachers: ~40M Transformer AND ~40M RWKV Teacher
# ---------------------------------------------------------------------------

class TeacherBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ffn: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = RMSNorm(d_model)
        self.w12 = nn.Linear(d_model, 2 * d_ffn, bias=False)
        self.w3 = nn.Linear(d_ffn, d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(self.ln1(x)).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).contiguous().view(B, T, C))
        a, b = self.w12(self.ln2(x)).chunk(2, dim=-1)
        x = x + self.w3(F.silu(a) * b)
        return x


class TeacherTransformer(nn.Module):
    """~40M dense Transformer teacher (12L, d=512, 8H, FFN=1408)."""

    def __init__(self, vocab_size: int = 2048, d_model: int = 512, n_layers: int = 12,
                 n_heads: int = 8, d_ffn: int = 1408, max_seq_len: int = 512):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([TeacherBlock(d_model, n_heads, d_ffn) for _ in range(n_layers)])
        self.ln_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.embed.weight

        head_dim = d_model // n_heads
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq).repeat_interleave(2, dim=-1)
        self.register_buffer("rope_cos", freqs.cos().view(1, 1, max_seq_len, head_dim))
        self.register_buffer("rope_sin", freqs.sin().view(1, 1, max_seq_len, head_dim))
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        T = idx.size(1)
        x = self.embed(idx)
        cos, sin = self.rope_cos[:, :, :T, :], self.rope_sin[:, :, :T, :]
        for blk in self.blocks:
            x = blk(x, cos, sin)
        return self.head(self.ln_f(x))


class TeacherRWKVBlock(nn.Module):
    """Full-precision RWKV-style gated linear recurrence block for the ~40M RWKV teacher."""

    def __init__(self, d_model: int, n_heads: int, d_ffn: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = RMSNorm(d_model)
        self.ln2 = RMSNorm(d_model)
        self.shift_att = nn.Parameter(torch.full((1, 1, d_model), 0.5))
        self.shift_ffn = nn.Parameter(torch.full((1, 1, d_model), 0.5))
        self.decay_bias = nn.Parameter(torch.full((1, n_heads, 1), -2.0))
        self.r_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.g_proj = nn.Linear(d_model, d_model, bias=False)
        self.w_proj = nn.Linear(d_model, n_heads, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.ffn_k = nn.Linear(d_model, d_ffn, bias=False)
        self.ffn_v = nn.Linear(d_ffn, d_model, bias=False)

    @staticmethod
    def _shift(x, m):
        return x * m + F.pad(x[:, :-1, :], (0, 0, 1, 0)) * (1.0 - m)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        H, D = self.n_heads, self.head_dim
        hs = self._shift(self.ln1(x), self.shift_att)
        r = self.r_proj(hs).view(B, T, H, D).transpose(1, 2)
        k = F.normalize(self.k_proj(hs).view(B, T, H, D), dim=-1).transpose(1, 2)
        v = self.v_proj(hs).view(B, T, H, D).transpose(1, 2)
        g = torch.sigmoid(self.g_proj(hs))

        log_w = -F.softplus(-self.w_proj(hs).transpose(1, 2) - self.decay_bias)
        cs = torch.cumsum(log_w, dim=-1)
        diff = cs.unsqueeze(-1) - cs.unsqueeze(-2)
        mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        decay = torch.exp(diff.clamp(max=0.0)) * mask
        out = ((r @ k.transpose(-1, -2)) * decay @ v).transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.o_proj(out * g)

        hs2 = self._shift(self.ln2(x), self.shift_ffn)
        x = x + self.ffn_v(F.relu(self.ffn_k(hs2)).pow(2))
        return x


class TeacherRWKV(nn.Module):
    """~40M dense RWKV teacher (12L, d=512, 16H, FFN=1920)."""

    def __init__(self, vocab_size: int = 2048, d_model: int = 512, n_layers: int = 12,
                 n_heads: int = 16, d_ffn: int = 1920, max_seq_len: int = 512):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([TeacherRWKVBlock(d_model, n_heads, d_ffn) for _ in range(n_layers)])
        self.ln_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.embed.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.embed(idx)
        for blk in self.blocks:
            if self.training:
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return self.head(self.ln_f(x))


# ---------------------------------------------------------------------------
# Stage 1 Chip Students: RWKV, Few-State RWKV, and Cross-Layer MLA
# ---------------------------------------------------------------------------

class TinyRecurrentBlock(nn.Module):
    """RWKV-style block; if `has_tmix=False`, uses ultra-cheap 4-tap causal depthwise conv (0 WKV SRAM!)."""

    def __init__(self, cfg: ChipConfig, block_id: int, has_tmix: bool = True):
        super().__init__()
        d = cfg.d_model
        self.d_model = d
        self.n_heads = cfg.n_heads
        self.head_dim = d // cfg.n_heads
        self.has_tmix = has_tmix
        n_p = cfg.n_passes

        self.ln1 = nn.ModuleList([RMSNorm(d) for _ in range(n_p)])
        self.ln2 = nn.ModuleList([RMSNorm(d) for _ in range(n_p)])
        self.shift_att = nn.ParameterList([nn.Parameter(torch.full((1, 1, d), 0.5)) for _ in range(n_p)])
        self.shift_ffn = nn.ParameterList([nn.Parameter(torch.full((1, 1, d), 0.5)) for _ in range(n_p)])
        seed = 0xACE1 + block_id * 97

        if has_tmix:
            self.decay_bias = nn.ParameterList([nn.Parameter(torch.full((1, cfg.n_heads, 1), -2.0)) for _ in range(n_p)])
            self.r_proj = QuantLinear(d, d, cfg.codec, n_p, cfg.lora_rank, sensitive=True, seed=seed + 1)
            self.k_proj = QuantLinear(d, d, cfg.codec, n_p, cfg.lora_rank, sensitive=True, seed=seed + 2)
            self.v_proj = QuantLinear(d, d, cfg.codec, n_p, cfg.lora_rank, sensitive=False, seed=seed + 3)
            self.g_proj = QuantLinear(d, d, cfg.codec, n_p, cfg.lora_rank, sensitive=True, seed=seed + 4)
            self.w_proj = QuantLinear(d, cfg.n_heads, "int4", n_p, 0, sensitive=True)
            self.o_proj = QuantLinear(d, d, cfg.codec, n_p, cfg.lora_rank, sensitive=False, seed=seed + 5)
        else:
            # Few-state local 4-tap causal depthwise conv (0 WKV SRAM!)
            self.local_conv = nn.Conv1d(d, d, kernel_size=4, groups=d, bias=False)

        self.ffn_k = QuantLinear(d, cfg.d_ffn, cfg.codec, n_p, cfg.lora_rank, sensitive=False, seed=seed + 6)
        self.ffn_v = QuantLinear(cfg.d_ffn, d, cfg.codec, n_p, cfg.lora_rank, sensitive=False, seed=seed + 7)

    @staticmethod
    def _token_shift(x: torch.Tensor, mix: torch.Tensor) -> torch.Tensor:
        return x * mix + F.pad(x[:, :-1, :], (0, 0, 1, 0)) * (1.0 - mix)

    def forward(self, x: torch.Tensor, pass_idx: int) -> torch.Tensor:
        B, T, C = x.shape
        h = self.ln1[pass_idx](x)
        if self.has_tmix:
            H, D = self.n_heads, self.head_dim
            hs = self._token_shift(h, self.shift_att[pass_idx])
            r = self.r_proj(hs, pass_idx).view(B, T, H, D).transpose(1, 2)
            k = F.normalize(self.k_proj(hs, pass_idx).view(B, T, H, D), dim=-1).transpose(1, 2)
            v = self.v_proj(hs, pass_idx).view(B, T, H, D).transpose(1, 2)
            g = torch.sigmoid(self.g_proj(hs, pass_idx))
            log_w = -F.softplus(-self.w_proj(hs, pass_idx).transpose(1, 2) - self.decay_bias[pass_idx])
            cs = torch.cumsum(log_w, dim=-1)
            diff = cs.unsqueeze(-1) - cs.unsqueeze(-2)
            causal_mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
            decay = torch.exp(diff.clamp(max=0.0)) * causal_mask
            out = ((r @ k.transpose(-1, -2)) * decay @ v).transpose(1, 2).contiguous().view(B, T, C)
            x = x + self.o_proj(out * g, pass_idx)
        else:
            # Causal 4-tap depthwise conv
            hc = F.pad(h.transpose(1, 2), (3, 0))
            x = x + self.local_conv(hc).transpose(1, 2)

        hs2 = self._token_shift(self.ln2[pass_idx](x), self.shift_ffn[pass_idx])
        x = x + self.ffn_v(F.relu(self.ffn_k(hs2, pass_idx)).pow(2), pass_idx)
        return x


class TinyMLABlock(nn.Module):
    """Cross-Layer Multi-Head Latent Attention (YOCO/DeepSeek-MLA style) block.

    Reads from ONE shared 32-dim INT8/Q4 latent KV stream `c_t` stored in 2 SRAM banks
    over the last 256 tokens — exact Transformer attention at 3-8x less SRAM than RWKV!
    """

    def __init__(self, cfg: ChipConfig, block_id: int):
        super().__init__()
        d = cfg.d_model
        d_lat = cfg.mla_latent_dim
        self.n_heads = cfg.n_heads
        self.head_dim = d // cfg.n_heads
        self.ctx_len = cfg.mla_ctx_len
        n_p = cfg.n_passes
        seed = 0xBEEF + block_id * 97

        self.ln1 = RMSNorm(d)
        self.ln2 = RMSNorm(d)
        self.local_conv = nn.Conv1d(d, d, kernel_size=4, groups=d, bias=False)
        self.q_proj = QuantLinear(d, d, cfg.codec, n_p, cfg.lora_rank, sensitive=True, seed=seed + 1)
        self.uk_proj = QuantLinear(d_lat, d, cfg.codec, n_p, 0, sensitive=True, seed=seed + 2)
        self.uv_proj = QuantLinear(d_lat, d, cfg.codec, n_p, 0, sensitive=True, seed=seed + 3)
        self.o_proj = QuantLinear(d, d, cfg.codec, n_p, cfg.lora_rank, sensitive=False, seed=seed + 4)
        self.ffn_k = QuantLinear(d, cfg.d_ffn, cfg.codec, n_p, cfg.lora_rank, sensitive=False, seed=seed + 5)
        self.ffn_v = QuantLinear(cfg.d_ffn, d, cfg.codec, n_p, cfg.lora_rank, sensitive=False, seed=seed + 6)

    def forward(self, x: torch.Tensor, c_lat: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        H, D = self.n_heads, self.head_dim
        h = self.ln1(x)
        # Local 4-tap conv + global sliding-window latent attention
        hc = self.local_conv(F.pad(h.transpose(1, 2), (3, 0))).transpose(1, 2)
        q = self.q_proj(h + hc).view(B, T, H, D).transpose(1, 2)
        k = self.uk_proj(c_lat).view(B, T, H, D).transpose(1, 2)
        v = self.uv_proj(c_lat).view(B, T, H, D).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)

        # Sliding-window causal mask (ctx_len=256 tokens matching SRAM ring buffer!)
        pos = torch.arange(T, device=x.device)
        dist = pos.unsqueeze(1) - pos.unsqueeze(0)
        win_mask = (dist >= 0) & (dist < self.ctx_len)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=win_mask)
        x = x + self.o_proj(y.transpose(1, 2).contiguous().view(B, T, C))
        x = x + self.ffn_v(F.relu(self.ffn_k(self.ln2(x))).pow(2))
        return x


class CausalSuffixCopyGate(nn.Module):
    """Jointly-trained zero-ROM SRAM suffix-copy gate over the 256-token story ring buffer."""

    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.gate = nn.Linear(d_model, 1)
        nn.init.constant_(self.gate.bias, -2.0)

    def forward(self, idx: torch.Tensor, h: torch.Tensor, base_logits: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        eq1 = idx.unsqueeze(2) == idx.unsqueeze(1)
        eq1_prev = F.pad(eq1[:, :-1, :-1], (1, 0, 1, 0), value=False)
        match2 = eq1 & eq1_prev
        pos = torch.arange(T, device=idx.device)
        strict_causal = (pos.unsqueeze(0) < pos.unsqueeze(1)) & ((pos.unsqueeze(1) - pos.unsqueeze(0)) <= 256)
        dist = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp(min=1).float()
        weights = (eq1.float() * 0.25 + match2.float() * 1.5) * strict_causal.unsqueeze(0) / dist.sqrt().unsqueeze(0)

        succ = F.pad(idx[:, 1:], (0, 1), value=0)
        copy_scores = torch.zeros(B, T, self.vocab_size, device=idx.device, dtype=base_logits.dtype)
        copy_scores.scatter_add_(2, succ.unsqueeze(1).expand(B, T, T), weights.to(base_logits.dtype))

        has_match = (copy_scores.sum(dim=-1, keepdim=True) > 0).to(base_logits.dtype)
        copy_probs = copy_scores / copy_scores.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        alpha = torch.sigmoid(self.gate(h)) * has_match * 0.35
        base_probs = F.softmax(base_logits, dim=-1)
        mixed = (1.0 - alpha) * base_probs + alpha * copy_probs
        return torch.log(mixed.clamp(min=1e-7))


class TinyChipLM(nn.Module):
    """Unified Goal-A chip model supporting RWKV, Few-State RWKV, and Cross-Layer MLA."""

    def __init__(self, cfg: ChipConfig, max_seq_len: int = 512):
        super().__init__()
        self.cfg = cfg
        self.vocab_table = nn.Parameter(torch.randn(cfg.vocab_size, cfg.vocab_rank) * 0.02)
        self.in_proj = nn.Linear(cfg.vocab_rank, cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.vocab_rank, bias=False) if cfg.split_head_proj else None

        if cfg.engram_entries > 0:
            self.engram_table = nn.Parameter(torch.randn(cfg.engram_entries, cfg.engram_dim) * 0.02)
            self.engram_proj = nn.Linear(cfg.engram_dim, cfg.d_model, bias=False)

        if cfg.arch == "mla":
            # First local layer encodes x -> shared compressed latent c_t (quantized to INT8/Q4 in SRAM!)
            self.pre_block = TinyRecurrentBlock(cfg, 0, has_tmix=False)
            self.latent_enc = QuantLinear(cfg.d_model, cfg.mla_latent_dim, "int4", 1, 0, sensitive=True)
            self.blocks = nn.ModuleList([TinyMLABlock(cfg, i) for i in range(cfg.unique_blocks - 1)])
            head_dim = cfg.d_model // cfg.n_heads
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
            t = torch.arange(max_seq_len).float()
            freqs = torch.outer(t, inv_freq).repeat_interleave(2, dim=-1)
            self.register_buffer("rope_cos", freqs.cos().view(1, 1, max_seq_len, head_dim))
            self.register_buffer("rope_sin", freqs.sin().view(1, 1, max_seq_len, head_dim))
        else:
            n_tmix = cfg.n_passes if cfg.n_tmix_layers < 0 else cfg.n_tmix_layers
            # Evenly space tmix layers across unique_blocks (e.g., layers 1 and 4 for 2/6)
            if n_tmix >= cfg.unique_blocks:
                tmix_set = set(range(cfg.unique_blocks))
            else:
                step = cfg.unique_blocks / max(n_tmix, 1)
                tmix_set = {int((i + 0.5) * step) for i in range(n_tmix)}
            self.blocks = nn.ModuleList([
                TinyRecurrentBlock(cfg, i, has_tmix=(i in tmix_set)) for i in range(cfg.unique_blocks)
            ])

        self.ln_f = RMSNorm(cfg.d_model)
        self.suffix_copy = CausalSuffixCopyGate(cfg.d_model, cfg.vocab_size) if cfg.use_suffix_copy else None

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        vt_q = quantize_int4_row(self.vocab_table)
        x = self.in_proj(F.embedding(idx, vt_q))

        if self.cfg.engram_entries > 0:
            prev = F.pad(idx[:, :-1], (1, 0), value=0)
            h_idx = ((idx * 1315423911 + prev * 2654435761) & 0x7FFFFFFF) % self.cfg.engram_entries
            x = x + self.engram_proj(F.embedding(h_idx, quantize_int4_row(self.engram_table)))

        if self.cfg.arch == "mla":
            T = idx.size(1)
            x = self.pre_block(x, pass_idx=0)
            c_lat = self.latent_enc(x)
            # Simulate INT8/Q4 SRAM quantization of the shared latent vector
            qmax = 127.0 if self.cfg.mla_kv_bits >= 8 else 7.0
            sc = c_lat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / qmax
            c_lat = ((c_lat / sc).round().clamp(-qmax, qmax) * sc - c_lat).detach() + c_lat
            cos, sin = self.rope_cos[:, :, :T, :], self.rope_sin[:, :, :T, :]
            for blk in self.blocks:
                x = blk(x, c_lat, cos, sin)
        else:
            for p in range(self.cfg.n_passes):
                x = self.blocks[p % self.cfg.unique_blocks](x, pass_idx=p)

        h = self.ln_f(x)
        r_out = self.out_proj(h) if self.out_proj is not None else F.linear(h, self.in_proj.weight.t())
        logits = F.linear(r_out, vt_q)
        if self.suffix_copy is not None:
            logits = self.suffix_copy(idx, h, logits)
        return logits


@torch.no_grad()
def evaluate_bpb(model: nn.Module, token_ids: torch.Tensor, total_utf8_bytes: int,
                 seq_len: int = 512, batch_size: int = 32, device: str = "cuda") -> float:
    was_training = model.training
    model.eval()
    try:
        total_nats = 0.0
        n_tokens = (len(token_ids) - 1) // seq_len * seq_len
        xs = token_ids[:n_tokens].view(-1, seq_len)
        ys = token_ids[1 : n_tokens + 1].view(-1, seq_len)
        for i in range(0, xs.size(0), batch_size):
            xb = xs[i : i + batch_size].to(device)
            yb = ys[i : i + batch_size].to(device)
            with torch.amp.autocast(device_type="cuda" if "cuda" in device else "cpu", dtype=torch.bfloat16):
                logits = model(xb)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1), reduction="sum")
            total_nats += loss.item()
        total_bits = total_nats / math.log(2.0)
        frac = n_tokens / max(len(token_ids) - 1, 1)
        return total_bits / (total_utf8_bytes * frac)
    finally:
        model.train(was_training)
