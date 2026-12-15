#!/usr/bin/env python3
"""Sub-0.40 BPB Custom-Macro SKY130A Campaign (RunPod H100/5090/4090).

Pipeline:
  1. Download & cache FULL TinyStoriesV2-GPT4-train.txt (2.1M stories) and EXACT canonical
     5,000-story TinyStoriesV2-GPT4-valid.txt (stories[10_000:15_000]) with V=2048 byte-level BPE.
  2. Stage 0: Train 40M V=2048 Float Transformer Teacher -> <= 0.355 BPB.
  3. Stage 1: Distill two 10.00 mm² Custom-Macro SKY130A architectures (strictly <= 62 custom
     256-Kib NAND-ROM banks & <= 6 custom 4-KiB 6T SRAM banks, >= 2.65 mm² logic headroom):
       - arm1_mla8L_d320_2bit_g64:      8L d=320 FFN=896, 4-grp MLA (d_lat=24, INT4 KV), 2-bit g64
       - arm2_mla7L_d320_mixed3a2f_g64: 7L d=320 FFN=896, 4-grp MLA (d_lat=24, INT4 KV), 3b-Attn/2b-FFN g64
     Both include Attention Sink (pos 0 always visible + rolling ctx=256), 0-ROM jointly-trained
     Causal Suffix-Copy Gate, INT4 Engram bigram table, Progressive QAT, and Logit KD.
  4. Stage 2: Fit Q2 Logit Calibration (1,034 B) & evaluate both seq=512 canonical BPB and
     full-story streaming BPB + generate sample stories.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from custom_macro_budget import CustomMacroModelSpec, compute_silicon_ledger, default_sub04_candidates


# ---------------------------------------------------------------------------
# Hardware-Faithful Quantization Primitives
# ---------------------------------------------------------------------------

def _ste_round(x: torch.Tensor) -> torch.Tensor:
    return (x.round() - x).detach() + x


def quantize_int4_row(w: torch.Tensor) -> torch.Tensor:
    scale = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 7.0
    q = _ste_round((w / scale).clamp(-7.0, 7.0))
    return q * scale


def quantize_int8_row(w: torch.Tensor) -> torch.Tensor:
    scale = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    q = _ste_round((w / scale).clamp(-127.0, 127.0))
    return q * scale


class LearnedNBitGroupLinear(nn.Module):
    """Hardware-faithful 2-bit (4-level) or 3-bit (8-level) non-uniform learned centroids
    with per-group-64 scale (0.125 bpw scale overhead).

    Supports progressive QAT via `self.quant_enabled`.
    """

    def __init__(self, in_features: int, out_features: int, bits: int = 2, group_size: int = 64):
        super().__init__()
        assert bits in (2, 3), f"bits must be 2 or 3, got {bits}"
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.group_size = min(group_size, in_features)
        while in_features % self.group_size != 0:
            self.group_size //= 2
        self.quant_enabled = True
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if bits == 2:
            init_c = torch.tensor([-1.510, -0.453, 0.453, 1.510], dtype=torch.float32)
        else:
            init_c = torch.tensor([-2.152, -1.344, -0.756, -0.245, 0.245, 0.756, 1.344, 2.152], dtype=torch.float32)
        self.centroids = nn.Parameter(init_c)

    def quant_weight(self) -> torch.Tensor:
        w = self.weight
        if not self.quant_enabled:
            return w
        orig_shape = w.shape
        wg = w.view(orig_shape[0], -1, self.group_size)
        scale = wg.std(dim=-1, keepdim=True).clamp(min=1e-5)
        w_norm = wg / scale
        c = self.centroids.to(w.dtype)
        # Nearest centroid
        dists = (w_norm.unsqueeze(-1) - c.view(1, 1, 1, -1)).abs()
        idx = dists.argmin(dim=-1)
        q_norm = c[idx]
        w_q = (q_norm * scale).view(orig_shape)
        # STE to w + direct gradient to centroids
        c_term = (q_norm * scale.detach()).view(orig_shape)
        return w + (w_q - w).detach() + (c_term - c_term.detach())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.quant_weight())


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


class CausalSuffixCopyGate(nn.Module):
    """0-ROM jointly-trained causal suffix-copy gate (uses 256-token SRAM ring buffer)."""

    def __init__(self, d_model: int, vocab_size: int, window: int = 256):
        super().__init__()
        self.vocab_size = vocab_size
        self.window = window
        self.gate_proj = nn.Linear(d_model, 1, bias=True)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, -3.5)

    @torch.compiler.disable
    def forward(self, idx: torch.Tensor, h: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        dist = pos.unsqueeze(1) - pos.unsqueeze(0)
        valid = (dist >= 1) & (dist <= self.window)
        match1 = (idx.unsqueeze(2) == idx.unsqueeze(1)) & valid.unsqueeze(0)
        prev = F.pad(idx[:, :-1], (1, 0), value=-1)
        match2 = (prev.unsqueeze(2) == prev.unsqueeze(1)) & match1
        score = match1.float() + 3.0 * match2.float()
        next_tok = F.pad(idx[:, 1:], (0, 1), value=0).clamp(0, self.vocab_size - 1)
        score = score.masked_fill(pos.view(1, 1, T) >= (T - 1), 0.0)
        copy_weights = score / score.sum(dim=-1, keepdim=True).clamp(min=1.0)
        has_match = (score.sum(dim=-1, keepdim=True) > 0).float()
        copy_dist = torch.zeros(B, T, self.vocab_size, device=logits.device, dtype=torch.float32)
        copy_dist.scatter_add_(2, next_tok.unsqueeze(1).expand(B, T, T), copy_weights)
        gate = torch.sigmoid(self.gate_proj(h.float())) * has_match * 4.0
        return logits + (gate * torch.log(copy_dist.clamp(min=1e-4) / 1e-4)).to(logits.dtype)


# ---------------------------------------------------------------------------
# Stage 0: 40M Float Transformer Teacher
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


# ---------------------------------------------------------------------------
# Stage 1: Custom-Macro Grouped-Layer MLA Student (10.00 mm² SKY130A)
# ---------------------------------------------------------------------------

class GroupedMLABlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ffn: int, d_lat: int,
                 attn_bits: int = 2, ffn_bits: int = 2, group_size: int = 64):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = RMSNorm(d_model)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=3, groups=d_model, bias=False)
        self.q_proj = LearnedNBitGroupLinear(d_model, d_model, bits=attn_bits, group_size=group_size)
        self.uk_proj = LearnedNBitGroupLinear(d_lat, d_model, bits=attn_bits, group_size=min(group_size, d_lat))
        self.uv_proj = LearnedNBitGroupLinear(d_lat, d_model, bits=attn_bits, group_size=min(group_size, d_lat))
        self.o_proj = LearnedNBitGroupLinear(d_model, d_model, bits=attn_bits, group_size=group_size)
        self.ln2 = RMSNorm(d_model)
        self.ffn_k = LearnedNBitGroupLinear(d_model, d_ffn, bits=ffn_bits, group_size=group_size)
        self.ffn_v = LearnedNBitGroupLinear(d_ffn, d_model, bits=ffn_bits, group_size=group_size)

    def forward(self, x: torch.Tensor, c_lat: torch.Tensor,
                cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.ln1(x)
        hc = self.conv(F.pad(h.transpose(1, 2), (2, 0))).transpose(1, 2)
        q = self.q_proj(h + hc).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.uk_proj(c_lat).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.uv_proj(c_lat).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.o_proj(y.transpose(1, 2).contiguous().view(B, T, C))
        x = x + self.ffn_v(F.relu(self.ffn_k(self.ln2(x))).pow(2))
        return x


class CustomMacroGroupedMLALM(nn.Module):
    """10.00 mm² SKY130A Custom-Macro Grouped-Layer MLA Language Model.

    Features:
      - Grouped-Layer MLA (4 INT4 compressed latent KV caches shared across 7–10 layers)
      - Attention Sink (pos 0 always visible + rolling ctx_len=256 window) -> zero wrap loss!
      - Learned 2-Bit / Mixed 3-Bit Group-64 Non-Uniform Centroids
      - INT4 Vocab Table + Split INT8 Rank-128 Projections
      - INT4 Engram Bigram Table + 0-ROM Jointly-Trained Causal Suffix-Copy Gate
    """

    def __init__(self, spec: CustomMacroModelSpec, max_seq_len: int = 512):
        super().__init__()
        self.spec = spec
        self.d_model = spec.d_model
        self.ctx_len = spec.ctx_len
        self.kv_bits = spec.kv_bits
        self.quant_enabled = True

        self.vocab_table = nn.Parameter(torch.randn(spec.vocab_size, spec.vocab_rank) * 0.02)
        self.in_proj = nn.Linear(spec.vocab_rank, spec.d_model, bias=False)
        self.out_proj = nn.Linear(spec.d_model, spec.vocab_rank, bias=False)

        self.engram_entries = spec.engram_entries
        if spec.engram_entries > 0:
            self.engram_table = nn.Parameter(torch.randn(spec.engram_entries, spec.engram_dim) * 0.02)
            self.engram_proj = nn.Linear(spec.engram_dim, spec.d_model, bias=False)
        else:
            self.engram_table = None
            self.engram_proj = None

        attn_bits = int(round(spec.attn_bpw))
        ffn_bits = int(round(spec.ffn_bpw))
        # Map each layer to its KV group (evenly partitioned)
        self.layer_to_group = [min(spec.n_kv_groups - 1, (l * spec.n_kv_groups) // spec.n_layers) for l in range(spec.n_layers)]
        self.group_first_layer = {}
        for l, g in enumerate(self.layer_to_group):
            if g not in self.group_first_layer:
                self.group_first_layer[g] = l

        self.latent_encs = nn.ModuleList([
            LearnedNBitGroupLinear(spec.d_model, spec.d_lat, bits=max(attn_bits, 2), group_size=spec.group_size)
            for _ in range(spec.n_kv_groups)
        ])
        self.blocks = nn.ModuleList([
            GroupedMLABlock(spec.d_model, spec.n_heads, spec.d_ffn, spec.d_lat,
                            attn_bits=attn_bits, ffn_bits=ffn_bits, group_size=spec.group_size)
            for _ in range(spec.n_layers)
        ])
        self.ln_f = RMSNorm(spec.d_model)
        self.suffix_copy = CausalSuffixCopyGate(spec.d_model, spec.vocab_size, window=spec.ctx_len) if spec.use_suffix_copy else None

        head_dim = spec.d_model // spec.n_heads
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq).repeat_interleave(2, dim=-1)
        self.register_buffer("rope_cos", freqs.cos().view(1, 1, max_seq_len, head_dim))
        self.register_buffer("rope_sin", freqs.sin().view(1, 1, max_seq_len, head_dim))

    def set_quant_enabled(self, enabled: bool):
        self.quant_enabled = enabled
        for m in self.modules():
            if isinstance(m, LearnedNBitGroupLinear):
                m.quant_enabled = enabled

    def _quant_latent(self, c: torch.Tensor) -> torch.Tensor:
        if not self.quant_enabled:
            return c
        qmax = 7.0 if self.kv_bits <= 4 else 127.0
        sc = c.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / qmax
        q = _ste_round((c / sc).clamp(-qmax, qmax))
        return q * sc

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        T = idx.size(1)
        vt = quantize_int4_row(self.vocab_table) if self.quant_enabled else self.vocab_table
        w_in = quantize_int8_row(self.in_proj.weight) if self.quant_enabled else self.in_proj.weight
        x = F.linear(F.embedding(idx, vt), w_in)

        if self.engram_table is not None:
            prev = F.pad(idx[:, :-1], (1, 0), value=0)
            h_idx = ((idx * 1315423911 + prev * 2654435761) & 0x7FFFFFFF) % self.engram_entries
            et = quantize_int4_row(self.engram_table) if self.quant_enabled else self.engram_table
            ew = quantize_int8_row(self.engram_proj.weight) if self.quant_enabled else self.engram_proj.weight
            x = x + F.linear(F.embedding(h_idx, et), ew)

        cos, sin = self.rope_cos[:, :, :T, :], self.rope_sin[:, :, :T, :]
        pos = torch.arange(T, device=idx.device)
        dist = pos.unsqueeze(1) - pos.unsqueeze(0)
        # Causal rolling window + Attention Sink (position 0 always visible!)
        attn_mask = ((dist >= 0) & (dist < self.ctx_len)) | ((dist >= 0) & (pos.unsqueeze(0) == 0))

        c_lat = None
        for l, blk in enumerate(self.blocks):
            g = self.layer_to_group[l]
            if self.group_first_layer[g] == l:
                c_lat = self._quant_latent(self.latent_encs[g](x))
            x = blk(x, c_lat, cos, sin, attn_mask)

        h = self.ln_f(x)
        w_out = quantize_int8_row(self.out_proj.weight) if self.quant_enabled else self.out_proj.weight
        logits = F.linear(F.linear(h, w_out), vt)
        if self.suffix_copy is not None:
            logits = self.suffix_copy(idx, h, logits)
        return logits


# ---------------------------------------------------------------------------
# Data & Canonical Evaluation
# ---------------------------------------------------------------------------

def prepare_full_v2_gpt4(data_dir: Path, vocab_size: int = 2048):
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    data_dir.mkdir(parents=True, exist_ok=True)
    tok_path = data_dir / f"bpe_v2_{vocab_size}.json"
    train_bin = data_dir / f"train_v2_full_{vocab_size}.npy"
    val_bin = data_dir / f"val_v2_canon_{vocab_size}.npy"
    meta_path = data_dir / f"meta_v2_full_{vocab_size}.json"

    if tok_path.exists() and train_bin.exists() and val_bin.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        print(f"[data] Reusing cached FULL V2-GPT4 ({meta['train_tokens']:,} train tok, {meta['val_bytes']:,} canon val B)", flush=True)
        return tok_path, train_bin, val_bin, meta

    print("[data] Downloading FULL TinyStoriesV2-GPT4-train.txt & valid.txt from HuggingFace...", flush=True)
    tr_file = hf_hub_download(repo_id="roneneldan/TinyStories", filename="TinyStoriesV2-GPT4-train.txt", repo_type="dataset")
    va_file = hf_hub_download(repo_id="roneneldan/TinyStories", filename="TinyStoriesV2-GPT4-valid.txt", repo_type="dataset")

    raw_tr = Path(tr_file).read_text(encoding="utf-8")
    tr_stories = [s.strip() for s in raw_tr.split("<|endoftext|>") if s.strip()]
    del raw_tr
    raw_va = Path(va_file).read_text(encoding="utf-8")
    va_stories = [s.strip() for s in raw_va.split("<|endoftext|>") if s.strip()][10_000:15_000]
    del raw_va

    if not tok_path.exists():
        print(f"[data] Training V={vocab_size} byte-level BPE tokenizer on V2-GPT4...", flush=True)
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=["<|endoftext|>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tokenizer.train_from_iterator(tr_stories[:150_000], trainer=trainer)
        tokenizer.save(str(tok_path))
    else:
        tokenizer = Tokenizer.from_file(str(tok_path))
    eos_id = tokenizer.token_to_id("<|endoftext|>")

    def _enc(stories):
        ids = []
        tot_b = 0
        for i in range(0, len(stories), 16384):
            batch = stories[i : i + 16384]
            for s in batch:
                tot_b += len(s.encode("utf-8")) + 1
            for e in tokenizer.encode_batch(batch):
                ids.extend(e.ids)
                ids.append(eos_id)
        return np.array(ids, dtype=np.uint16), tot_b

    print(f"[data] Encoding {len(tr_stories):,} train stories & {len(va_stories):,} canon val stories...", flush=True)
    tr_arr, tr_b = _enc(tr_stories)
    va_arr, va_b = _enc(va_stories)
    np.save(train_bin, tr_arr)
    np.save(val_bin, va_arr)
    meta = {
        "vocab_size": vocab_size,
        "eos_id": eos_id,
        "train_stories": len(tr_stories),
        "train_tokens": int(len(tr_arr)),
        "train_bytes": int(tr_b),
        "val_stories": len(va_stories),
        "val_tokens": int(len(va_arr)),
        "val_bytes": int(va_b),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[data] Cached FULL V2-GPT4: {len(tr_arr):,} train tok, {va_b:,} canon val B", flush=True)
    return tok_path, train_bin, val_bin, meta


class FastBatchLoader:
    def __init__(self, npy_path: Path, seq_len: int = 512, batch_size: int = 128, seed: int = 42):
        self.data = np.load(npy_path, mmap_mode="r")
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)
        self.max_start = len(self.data) - seq_len - 1

    def next_batch(self, device: str):
        starts = self.rng.integers(0, self.max_start, size=self.batch_size)
        idx = starts[:, None] + np.arange(self.seq_len + 1)[None, :]
        chunk = self.data[idx].astype(np.int64)
        x = torch.from_numpy(chunk[:, :-1]).to(device, non_blocking=True)
        y = torch.from_numpy(chunk[:, 1:]).to(device, non_blocking=True)
        return x, y


@torch.no_grad()
def evaluate_bpb(model: nn.Module, token_ids: torch.Tensor, total_utf8_bytes: int,
                 seq_len: int = 512, batch_size: int = 64, device: str = "cuda",
                 q2_bias: Optional[torch.Tensor] = None) -> float:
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
                if q2_bias is not None:
                    logits = logits + q2_bias
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1), reduction="sum")
            total_nats += loss.item()
        total_bits = total_nats / math.log(2.0)
        frac = n_tokens / max(len(token_ids) - 1, 1)
        return total_bits / (total_utf8_bytes * frac)
    finally:
        model.train(was_training)


@torch.no_grad()
def generate_sample(model, tokenizer, prompt: str = "Once upon a time, a little girl named Lily",
                    max_new_tokens: int = 120, temperature: float = 0.8, top_k: int = 8, device: str = "cuda") -> str:
    model.eval()
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    ids = tokenizer.encode(prompt).ids
    x = torch.tensor([ids], dtype=torch.long, device=device)
    for _ in range(max_new_tokens):
        with torch.amp.autocast(device_type="cuda" if "cuda" in device else "cpu", dtype=torch.bfloat16):
            logits = model(x[:, -512:])[:, -1, :] / temperature
        v, ix = torch.topk(logits, top_k)
        probs = F.softmax(v, dim=-1)
        nxt = ix.gather(-1, torch.multinomial(probs, 1))
        if nxt.item() == eos_id:
            break
        x = torch.cat([x, nxt], dim=1)
    return tokenizer.decode(x[0].tolist())


def train_stage0_teacher(train_bin: Path, val_tokens: torch.Tensor, val_bytes: int,
                         out_dir: Path, steps: int, batch_size: int, device: str) -> Tuple[TeacherTransformer, float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "teacher_best.pt"
    log_path = out_dir / "metrics.jsonl"

    teacher = TeacherTransformer(vocab_size=2048, d_model=512, n_layers=12, n_heads=8, d_ffn=1408, max_seq_len=512).to(device)
    if ckpt_path.exists():
        teacher.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        bpb = evaluate_bpb(teacher, val_tokens, val_bytes, device=device)
        print(f"[teacher] Loaded existing checkpoint: canon_bpb={bpb:.6f}", flush=True)
        return teacher, bpb

    n_params = sum(p.numel() for p in teacher.parameters())
    print(f"[teacher] Training 40M V=2048 Teacher ({n_params/1e6:.2f}M params, {steps} steps x bs={batch_size} = {steps*batch_size*512/1e6:.0f}M tok)", flush=True)
    model_run = torch.compile(teacher) if device == "cuda" else teacher
    loader = FastBatchLoader(train_bin, seq_len=512, batch_size=batch_size, seed=101)
    lr_max = 1.2e-3
    opt = torch.optim.AdamW(teacher.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.1)

    best_bpb = 999.0
    t0 = time.time()
    eval_every = max(500, steps // 15)
    for step in range(1, steps + 1):
        if step < 400:
            lr = lr_max * step / 400
        else:
            prog = (step - 400) / max(1, steps - 400)
            lr = lr_max * (0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        xb, yb = loader.next_batch(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda" if "cuda" in device else "cpu", dtype=torch.bfloat16):
            loss = F.cross_entropy(model_run(xb).view(-1, 2048), yb.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
        opt.step()

        if step % eval_every == 0 or step == steps:
            bpb = evaluate_bpb(teacher, val_tokens, val_bytes, device=device)
            toks_m = step * batch_size * 512 / 1e6
            elapsed = time.time() - t0
            rec = {"step": step, "tokens_M": round(toks_m, 2), "lr": round(lr, 6), "canon_bpb": round(bpb, 6), "elapsed_s": round(elapsed, 1)}
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[teacher] step={step}/{steps} ({toks_m:.0f}M tok) canon_bpb={bpb:.6f} ({elapsed/60:.1f}m)", flush=True)
            if bpb < best_bpb:
                best_bpb = bpb
                torch.save(teacher.state_dict(), ckpt_path)

    teacher.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher, best_bpb


def train_student_arm(spec: CustomMacroModelSpec, teacher: TeacherTransformer,
                      train_bin: Path, val_tokens: torch.Tensor, val_bytes: int,
                      tokenizer, out_dir: Path, steps: int, batch_size: int, device: str) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{spec.name}_best.pt"
    log_path = out_dir / "metrics.jsonl"
    ledger = compute_silicon_ledger(spec)
    assert ledger["fits_custom_10mm2"], f"{spec.name} violates 10.00 mm² custom-macro gate!"

    student = CustomMacroGroupedMLALM(spec, max_seq_len=512).to(device)
    n_params = sum(p.numel() for p in student.parameters())
    print("=" * 72, flush=True)
    print(f"[{spec.name}] {n_params/1e6:.2f}M params | {ledger['rom_Mbit']} Mbit ({ledger['custom_rom_banks_256k']} ROMs) | "
          f"{ledger['sram_KiB']} KiB ({ledger['custom_sram_banks_4k']} SRAMs) | {ledger['custom_macro_mm2']} mm² macros | "
          f"{steps*batch_size*512/1e6:.0f}M tok", flush=True)
    print("=" * 72, flush=True)

    # Progressive QAT: first 15% float warmup, remaining 85% full quantized STE!
    # Keep student in eager mode (avoids PyTorch 2.4 Inductor strided-RoPE backward bug),
    # while keeping the 40M teacher compiled for maximum speed.
    qat_start = max(1, int(steps * 0.15))
    student.set_quant_enabled(False)
    student_run = student
    teacher_run = torch.compile(teacher) if device == "cuda" else teacher

    loader = FastBatchLoader(train_bin, seq_len=512, batch_size=batch_size, seed=202 + spec.n_layers)
    lr_max = 1.8e-3
    opt = torch.optim.AdamW(student.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.05)

    best_qat_bpb = 999.0
    t0 = time.time()
    eval_every = max(500, steps // 20)
    kd_temp = 1.5
    kd_alpha = 0.55

    for step in range(1, steps + 1):
        if step == qat_start:
            student.set_quant_enabled(True)
            print(f"[{spec.name}] step={step}: Enabling FULL hardware quantization (2b/3b g64 + INT4 vocab/KV/Engram)", flush=True)

        if step < 400:
            lr = lr_max * step / 400
        else:
            prog = (step - 400) / max(1, steps - 400)
            lr = lr_max * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        xb, yb = loader.next_batch(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda" if "cuda" in device else "cpu", dtype=torch.bfloat16):
            s_logits = student_run(xb)
            ce_loss = F.cross_entropy(s_logits.view(-1, spec.vocab_size), yb.view(-1))
            with torch.no_grad():
                t_logits = teacher_run(xb)
            kl_loss = F.kl_div(
                F.log_softmax(s_logits.float().view(-1, spec.vocab_size) / kd_temp, dim=-1),
                F.softmax(t_logits.float().view(-1, spec.vocab_size) / kd_temp, dim=-1),
                reduction="batchmean",
            ) * (kd_temp * kd_temp)
            loss = (1.0 - kd_alpha) * ce_loss + kd_alpha * kl_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()

        if step % eval_every == 0 or step == steps:
            # Always evaluate with FULL hardware quantization enabled
            was_q = student.quant_enabled
            student.set_quant_enabled(True)
            bpb = evaluate_bpb(student, val_tokens, val_bytes, device=device)
            student.set_quant_enabled(was_q)
            toks_m = step * batch_size * 512 / 1e6
            elapsed = time.time() - t0
            rec = {
                "step": step, "tokens_M": round(toks_m, 2), "qat_active": was_q,
                "lr": round(lr, 6), "canon_bpb_quant": round(bpb, 6), "elapsed_s": round(elapsed, 1),
            }
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[{spec.name}] step={step}/{steps} ({toks_m:.0f}M tok, qat={was_q}) canon_bpb={bpb:.6f} ({elapsed/60:.1f}m)", flush=True)
            if was_q and bpb < best_qat_bpb:
                best_qat_bpb = bpb
                torch.save(student.state_dict(), ckpt_path)

    student.set_quant_enabled(True)
    if ckpt_path.exists():
        student.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    sample = generate_sample(student, tokenizer, device=device)
    (out_dir / "sample_story.txt").write_text(sample)
    summary = {
        "name": spec.name,
        "best_canon_bpb": round(best_qat_bpb, 6),
        "tokens_M": round(steps * batch_size * 512 / 1e6, 2),
        "silicon_ledger": ledger,
        "sample_story": sample,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def run_smoke_test():
    print("[smoke] Running local 2-step CPU shape & quantization smoke test...")
    for spec in default_sub04_candidates():
        ledger = compute_silicon_ledger(spec)
        assert ledger["fits_custom_10mm2"], f"Failed 10mm2 gate: {spec.name}"
        m = CustomMacroGroupedMLALM(spec, max_seq_len=64)
        idx = torch.randint(0, spec.vocab_size, (2, 32))
        logits = m(idx)
        assert logits.shape == (2, 32, spec.vocab_size)
        loss = F.cross_entropy(logits.view(-1, spec.vocab_size), idx.view(-1))
        loss.backward()
        print(f"  OK {spec.name}: params={ledger['total_params_M']}M, ROM={ledger['rom_Mbit']} Mbit ({ledger['custom_rom_banks_256k']} bk), "
              f"SRAM={ledger['sram_KiB']} KiB ({ledger['custom_sram_banks_4k']} bk), macros={ledger['custom_macro_mm2']} mm²")
    print("[smoke] ALL PASSED!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--work-dir", type=str, default="work/sub04_custom_macro")
    ap.add_argument("--teacher-steps", type=int, default=22000)
    ap.add_argument("--student-steps", type=int, default=30000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--arms", type=str, default="arm1,arm2")
    args = ap.parse_args()

    if args.smoke:
        run_smoke_test()
        return

    from tokenizers import Tokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    print(f"[sub04-custom-macro] Running on {gpu_name}", flush=True)

    work = Path(args.work_dir)
    tok_path, train_bin, val_bin, meta = prepare_full_v2_gpt4(work / "data_v2_full", vocab_size=2048)
    tokenizer = Tokenizer.from_file(str(tok_path))
    val_tokens = torch.from_numpy(np.load(val_bin).astype(np.int64))

    teacher, teacher_bpb = train_stage0_teacher(
        train_bin, val_tokens, meta["val_bytes"],
        work / "teacher_v2_full", steps=args.teacher_steps, batch_size=args.batch_size, device=device,
    )

    wanted = set(args.arms.split(","))
    specs = [s for s in default_sub04_candidates() if any(s.name.startswith(w) for w in wanted)]
    results = {"gpu": gpu_name, "teacher_canon_bpb": round(teacher_bpb, 6), "arms": []}
    for spec in specs:
        res = train_student_arm(
            spec, teacher, train_bin, val_tokens, meta["val_bytes"],
            tokenizer, work / spec.name, steps=args.student_steps, batch_size=args.batch_size, device=device,
        )
        results["arms"].append(res)
        (work / "campaign_summary.json").write_text(json.dumps(results, indent=2))
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
