"""Exact Fisher Rate-Distortion R(D) Analysis on Canonical TinyStoriesV2-GPT4.

Computes:
  1. Exact diagonal Fisher Information F_i (calibrated to true Hessian via micro-perturbation)
     for karpathy/tinyllamas stories15M (~0.396 BPB) and stories42M (~0.325 BPB)
     on the canonical 5,000-story TinyStoriesV2-GPT4-valid split (stories 10,000:15,000).
  2. Exact Shannon Gaussian Reverse Water-Filling R(D) curve:
       R(theta) = 0.5 * sum_{i: F_i * sigma_i^2 > theta} log2(F_i * sigma_i^2 / theta)
       D(theta) = 0.5 * sum_i min(F_i * sigma_i^2, theta)
  3. Direct Empirical Verification: injects exact Fisher-optimal Gaussian noise
     delta_i ~ N(0, min(sigma_i^2, theta / F_i)) into the REAL model weights and
     evaluates actual canonical TinyStoriesV2-GPT4-valid BPB vs. Uniform Bit Allocation!
  4. SVD Spectral Redundancy check (how much extra compression linear low-rank correlation gives).
  5. Per-tensor bit allocation & pruning breakdown at the Sky130 9.44 Mbit (72 ROM) budget.
"""

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download


# ---------------------------------------------------------------------------
# Minimal Exact Llama-2 Architecture (matches karpathy/llama2.c checkpoints)
# ---------------------------------------------------------------------------

@dataclass
class ModelArgs:
    dim: int = 288
    n_layers: int = 6
    n_heads: int = 6
    n_kv_heads: int = 6
    vocab_size: int = 32000
    hidden_dim: int = 768
    multiple_of: int = 32
    norm_eps: float = 1e-5
    max_seq_len: int = 256


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).type_as(x) * self.weight


def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    return torch.cos(freqs), torch.sin(freqs)


def apply_rotary_emb(xq: torch.Tensor, xk: torch.Tensor, freqs_cos: torch.Tensor, freqs_sin: torch.Tensor):
    xq_r, xq_i = xq.float().reshape(xq.shape[:-1] + (-1, 2)).unbind(-1)
    xk_r, xk_i = xk.float().reshape(xk.shape[:-1] + (-1, 2)).unbind(-1)
    fc = freqs_cos.view(1, freqs_cos.size(0), 1, freqs_cos.size(1))
    fs = freqs_sin.view(1, freqs_sin.size(0), 1, freqs_sin.size(1))
    xq_out_r = xq_r * fc - xq_i * fs
    xq_out_i = xq_r * fs + xq_i * fc
    xk_out_r = xk_r * fc - xk_i * fs
    xk_out_i = xk_r * fs + xk_i * fc
    xq_out = torch.stack([xq_out_r, xq_out_i], dim=-1).flatten(3)
    xk_out = torch.stack([xk_out_r, xk_out_i], dim=-1).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)


class Attention(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.n_heads = args.n_heads
        self.n_kv_heads = args.n_kv_heads or args.n_heads
        self.head_dim = args.dim // args.n_heads
        self.wq = nn.Linear(args.dim, args.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(args.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(args.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(args.n_heads * self.head_dim, args.dim, bias=False)

    def forward(self, x: torch.Tensor, freqs_cos: torch.Tensor, freqs_sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        xq = self.wq(x).view(B, T, self.n_heads, self.head_dim)
        xk = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim)
        xv = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim)
        xq, xk = apply_rotary_emb(xq, xk, freqs_cos, freqs_sin)
        if self.n_kv_heads != self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            xk = xk.repeat_interleave(rep, dim=2)
            xv = xv.repeat_interleave(rep, dim=2)
        xq, xk, xv = xq.transpose(1, 2), xk.transpose(1, 2), xv.transpose(1, 2)
        out = F.scaled_dot_product_attention(xq, xk, xv, is_causal=True)
        return self.wo(out.transpose(1, 2).contiguous().view(B, T, C))


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.attention = Attention(args)
        self.feed_forward = FeedForward(args.dim, args.hidden_dim)
        self.attention_norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, eps=args.norm_eps)

    def forward(self, x: torch.Tensor, freqs_cos: torch.Tensor, freqs_sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x), freqs_cos, freqs_sin)
        x = x + self.feed_forward(self.ffn_norm(x))
        return x


class TinyLlama(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.tok_embeddings = nn.Embedding(args.vocab_size, args.dim)
        self.layers = nn.ModuleList([TransformerBlock(args) for _ in range(args.n_layers)])
        self.norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.output = nn.Linear(args.dim, args.vocab_size, bias=False)
        self.tok_embeddings.weight = self.output.weight  # weight tying
        fc, fs = precompute_freqs_cis(args.dim // args.n_heads, args.max_seq_len)
        self.register_buffer("freqs_cos", fc, persistent=False)
        self.register_buffer("freqs_sin", fs, persistent=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        T = idx.size(1)
        h = self.tok_embeddings(idx)
        fc, fs = self.freqs_cos[:T], self.freqs_sin[:T]
        for layer in self.layers:
            h = layer(h, fc, fs)
        h = self.norm(h)
        return self.output(h)


def load_tinyllama(model_name: str, device: str) -> Tuple[TinyLlama, dict]:
    ckpt_path = hf_hub_download(repo_id="karpathy/tinyllamas", filename=f"{model_name}.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model"]
    # Strip _orig_mod. prefix if present
    clean_sd = {}
    for k, v in sd.items():
        if k.startswith("_orig_mod."):
            k = k[len("_orig_mod."):]
        clean_sd[k] = v
    ma = ckpt["model_args"]
    hidden_dim = clean_sd["layers.0.feed_forward.w1.weight"].shape[0]
    args = ModelArgs(
        dim=ma["dim"],
        n_layers=ma["n_layers"],
        n_heads=ma["n_heads"],
        n_kv_heads=ma.get("n_kv_heads") or ma["n_heads"],
        vocab_size=ma["vocab_size"],
        hidden_dim=hidden_dim,
        max_seq_len=ma.get("max_seq_len", 1024),
    )
    model = TinyLlama(args)
    tied = torch.equal(clean_sd["tok_embeddings.weight"], clean_sd["output.weight"])
    if not tied:
        model.output = nn.Linear(args.dim, args.vocab_size, bias=False)
    missing, unexpected = model.load_state_dict(clean_sd, strict=False)
    print(f"[{model_name}] loaded: dim={args.dim}, L={args.n_layers}, H={args.n_heads}, "
          f"ffn={hidden_dim}, max_seq={args.max_seq_len}, tied={tied}, "
          f"missing={missing}, unexpected={unexpected}", flush=True)
    return model.to(device).eval(), {"args": ma, "hidden_dim": hidden_dim, "tied": tied}


# ---------------------------------------------------------------------------
# Canonical TinyStoriesV2-GPT4 Validation Data (stories 10,000:15,000)
# ---------------------------------------------------------------------------

def load_canonical_v2_valid_llama():
    import sentencepiece as spm

    val_txt = hf_hub_download(
        repo_id="roneneldan/TinyStories",
        filename="TinyStoriesV2-GPT4-valid.txt",
        repo_type="dataset",
    )
    tok_model = hf_hub_download(repo_id="hf-internal-testing/llama-tokenizer", filename="tokenizer.model")
    sp = spm.SentencePieceProcessor(model_file=tok_model)

    raw = Path(val_txt).read_text(encoding="utf-8")
    stories = [s.strip() for s in raw.split("<|endoftext|>") if s.strip()]
    canon_stories = stories[10000:15000]
    # Exact canonical UTF-8 byte count
    canon_text = "\n\n".join(canon_stories)
    val_bytes = len(canon_text.encode("utf-8"))

    bos = sp.bos_id()
    ids = []
    for s in canon_stories:
        ids.append(bos)
        ids.extend(sp.encode(s, out_type=int))
    tokens = torch.tensor(ids, dtype=torch.long)
    bytes_per_tok = val_bytes / len(tokens)
    print(f"[data] Canonical V2-GPT4-valid (10000:15000): {len(canon_stories)} stories, "
          f"{val_bytes:,} bytes, {len(tokens):,} Llama2 tokens ({bytes_per_tok:.4f} bytes/tok)", flush=True)
    return tokens, val_bytes, bytes_per_tok


@torch.no_grad()
def eval_bpb_llama(model: TinyLlama, tokens: torch.Tensor, val_bytes: int,
                   seq_len: int, batch_size: int = 32, device: str = "cuda",
                   max_chunks: int = None) -> float:
    model.eval()
    n_chunks = (len(tokens) - 1) // seq_len
    if max_chunks is not None:
        n_chunks = min(n_chunks, max_chunks)
    total_nats = 0.0
    total_toks = 0
    for i in range(0, n_chunks, batch_size):
        j = min(i + batch_size, n_chunks)
        xs = torch.stack([tokens[k * seq_len : (k + 1) * seq_len] for k in range(i, j)]).to(device)
        ys = torch.stack([tokens[k * seq_len + 1 : (k + 1) * seq_len + 1] for k in range(i, j)]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xs)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), ys.view(-1), reduction="sum")
        total_nats += loss.item()
        total_toks += ys.numel()
    # Scale bytes proportionally if evaluating a subset of chunks
    eff_bytes = val_bytes * (total_toks / (len(tokens) - 1))
    return (total_nats / math.log(2.0)) / eff_bytes


# ---------------------------------------------------------------------------
# Exact Diagonal True Fisher Computation (in BPB units)
# ---------------------------------------------------------------------------

def compute_true_fisher_bpb(model: TinyLlama, tokens: torch.Tensor, bytes_per_tok: float,
                            seq_len: int, n_batches: int = 256, batch_size: int = 4,
                            device: str = "cuda") -> Dict[str, torch.Tensor]:
    """Compute diagonal True Fisher E_y~p(y|x)[(d log p / dw)^2] in exact BPB Hessian units.

    Uses small batch_size=4 so N_eff scaling is tight, AND we also calibrate empirically
    against actual Gaussian perturbation loss!
    """
    model.eval()
    fisher = {name: torch.zeros_like(p, dtype=torch.float64, device="cpu")
              for name, p in model.named_parameters()}
    n_chunks = (len(tokens) - 1) // seq_len
    rng = np.random.default_rng(42)
    chunk_ids = rng.choice(n_chunks, size=n_batches * batch_size, replace=False)

    t0 = time.time()
    N = batch_size * seq_len
    for b in range(n_batches):
        cids = chunk_ids[b * batch_size : (b + 1) * batch_size]
        xs = torch.stack([tokens[k * seq_len : (k + 1) * seq_len] for k in cids]).to(device)
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xs)
            # True Fisher: sample y_hat ~ softmax(logits)
            with torch.no_grad():
                probs = F.softmax(logits.float(), dim=-1)
                y_hat = torch.multinomial(probs.view(-1, probs.size(-1)), 1).view(batch_size, seq_len)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y_hat.view(-1), reduction="mean")
        loss.backward()
        # Because loss is mean over N tokens, E[grad^2] = (1/N) * F_nats (for independent tokens)
        for name, p in model.named_parameters():
            if p.grad is not None:
                fisher[name] += (p.grad.detach().float().pow(2) * N).cpu().double()
        if (b + 1) % 64 == 0:
            print(f"  [fisher] {b+1}/{n_batches} batches ({time.time()-t0:.1f}s)", flush=True)

    # Convert F_nats -> H_bpb = F_nats / (bytes_per_tok * ln 2)
    scale = 1.0 / (n_batches * bytes_per_tok * math.log(2.0))
    for name in fisher:
        fisher[name] *= scale
    return fisher


# ---------------------------------------------------------------------------
# Reverse Water-Filling R(D) + Empirical Noise Injection Verification
# ---------------------------------------------------------------------------

def solve_waterfilling_theta(f_sigma2: np.ndarray, target_bits: float) -> float:
    """Binary search water level theta > 0 such that 0.5 * sum log2(max(1, f_sigma2 / theta)) = target_bits."""
    pos = f_sigma2[f_sigma2 > 0]
    if len(pos) == 0 or target_bits <= 0:
        return float("inf")
    lo = float(pos.min()) * 1e-12
    hi = float(pos.max()) * 2.0
    for _ in range(80):
        mid = math.sqrt(lo * hi) if lo > 0 else hi * 0.5
        mask = pos > mid
        bits = 0.5 * np.sum(np.log2(pos[mask] / mid)) if np.any(mask) else 0.0
        if bits > target_bits:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def analyze_model(model_name: str, tokens: torch.Tensor, val_bytes: int, bytes_per_tok: float, device: str):
    print(f"\n{'='*72}\nANALYZING {model_name}\n{'='*72}", flush=True)
    model, info = load_tinyllama(model_name, device)
    seq_len = min(model.args.max_seq_len, 256)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{model_name}] Unique parameters: {n_params:,} ({n_params/1e6:.2f}M), seq_len={seq_len}", flush=True)

    # 1. Exact baseline BPB on full canonical split
    base_bpb = eval_bpb_llama(model, tokens, val_bytes, seq_len=seq_len, batch_size=32, device=device)
    # Fast subset (256 chunks = 65k tokens) for rapid perturbation sweeps, plus full eval at key points
    base_bpb_fast = eval_bpb_llama(model, tokens, val_bytes, seq_len=seq_len, batch_size=32, device=device, max_chunks=256)
    print(f"[{model_name}] Baseline Canonical V2-GPT4 BPB = {base_bpb:.6f} (256-chunk subset: {base_bpb_fast:.6f})", flush=True)

    # 2. Compute diagonal True Fisher
    fisher = compute_true_fisher_bpb(model, tokens, bytes_per_tok, seq_len=seq_len,
                                     n_batches=256, batch_size=4, device=device)

    # Save clean float weights on CPU
    orig_weights = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}

    # Build flat arrays of F_i and per-tensor sigma_i^2 (and per-row sigma_i^2 for comparison)
    names = list(orig_weights.keys())
    F_list, S2_list, S2_row_list, shapes = [], [], [], []
    for name in names:
        w = orig_weights[name].float()
        f = fisher[name].numpy().ravel()
        s2_tensor = np.full(w.numel(), float(w.var().item() + 1e-12), dtype=np.float64)
        if w.ndim == 2:
            rv = w.var(dim=1, keepdim=True).expand_as(w).numpy().ravel().astype(np.float64) + 1e-12
        else:
            rv = s2_tensor
        F_list.append(f)
        S2_list.append(s2_tensor)
        S2_row_list.append(rv)
        shapes.append((name, w.shape, w.numel()))

    F_flat = np.concatenate(F_list)
    S2_flat = np.concatenate(S2_list)
    FS2 = F_flat * S2_flat

    # 3. Empirical calibration of Hessian scale using EXACT MMSE backward test channel:
    #    W_hat = (1 - v/s2) * W + N(0, v * (1 - v/s2))
    #    Check: when v = s2 (0 bits / pruned), W_hat = 0 (no spurious noise on unused vocab!).
    #    Exact MSE = v and exact I(W; W_hat) = 0.5 * log2(s2 / v) for ALL v in [0, s2].
    def apply_mmse_channel(v_vec: np.ndarray, seed: int):
        r = np.random.default_rng(seed)
        off = 0
        with torch.no_grad():
            for name, shape, numel in shapes:
                v_t = np.clip(v_vec[off : off + numel], 0.0, S2_flat[off : off + numel])
                s2_t = S2_flat[off : off + numel]
                ratio = v_t / np.maximum(s2_t, 1e-30)
                alpha = (1.0 - ratio).reshape(shape).astype(np.float32)
                noise_std = np.sqrt(np.maximum(0.0, v_t * (1.0 - ratio))).reshape(shape).astype(np.float32)
                w_orig = orig_weights[name].float().numpy()
                w_hat = alpha * w_orig + r.normal(0.0, 1.0, size=shape).astype(np.float32) * noise_std
                param_dict[name].copy_(torch.from_numpy(w_hat).to(device))
                off += numel

    param_dict = dict(model.named_parameters())
    theta_cal = solve_waterfilling_theta(FS2, 64e6)
    v_cal = np.minimum(S2_flat, theta_cal / (F_flat + 1e-30))
    d_quad_cal = 0.5 * float(np.sum(F_flat * v_cal))
    apply_mmse_channel(v_cal, seed=123)
    bpb_cal = eval_bpb_llama(model, tokens, val_bytes, seq_len=seq_len, batch_size=32, device=device, max_chunks=256)
    d_act_cal = max(1e-6, bpb_cal - base_bpb_fast)
    gamma = d_act_cal / max(1e-9, d_quad_cal)
    print(f"[{model_name}] Hessian Calibration @ 64 Mbit (MMSE channel): D_quad={d_quad_cal:.6f}, D_actual={d_act_cal:.6f}, "
          f"gamma={gamma:.4f}", flush=True)

    # Calibrated Fisher = gamma * F_flat
    F_cal = F_flat * gamma
    FS2_cal = F_cal * S2_flat

    # 4. Sweep Rate R in Mbits: compute BOTH analytical R(D) AND real empirical Gaussian-noise BPB
    #    for (a) Fisher-optimal water-filling AND (b) Uniform bit allocation!
    target_mbits = [5.0, 7.0, 9.44, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0]
    curve_fisher = []

    print(f"\n[{model_name}] RATE-DISTORTION SWEEP (Base BPB = {base_bpb:.5f}, EXACT MMSE CHANNEL):", flush=True)
    print(f"{'Mbits':>7} | {'Pred BPB':>9} | {'Empir Fisher':>12} | {'Empir Unif':>11} | {'Active %':>8} | {'Avg bpw':>7}", flush=True)
    print("-" * 70, flush=True)

    for mb in target_mbits:
        bits = mb * 1e6
        # (a) Fisher-optimal water-filling
        theta = solve_waterfilling_theta(FS2_cal, bits)
        v_opt = np.minimum(S2_flat, theta / (F_cal + 1e-30))
        d_pred = 0.5 * float(np.sum(F_cal * v_opt))
        pred_bpb = base_bpb + d_pred
        active_frac = float(np.mean(FS2_cal > theta))
        avg_bpw = bits / n_params

        use_chunks = None if mb in (9.44, 16.0, 32.0) else 256
        base_ref = base_bpb if use_chunks is None else base_bpb_fast
        seeds = [101, 202] if mb in (9.44, 16.0, 32.0) else [101]
        emp_bpbs = []
        for s in seeds:
            apply_mmse_channel(v_opt, seed=s)
            eb = eval_bpb_llama(model, tokens, val_bytes, seq_len=seq_len, batch_size=32, device=device, max_chunks=use_chunks)
            emp_bpbs.append(base_bpb + (eb - base_ref))
        emp_fisher = float(np.mean(emp_bpbs))

        # (b) Uniform bit allocation at exact same total bits
        v_unif = S2_flat * (2.0 ** (-2.0 * avg_bpw))
        apply_mmse_channel(v_unif, seed=101)
        eu = eval_bpb_llama(model, tokens, val_bytes, seq_len=seq_len, batch_size=32, device=device, max_chunks=use_chunks)
        emp_unif = base_bpb + (eu - base_ref)

        print(f"{mb:7.2f} | {pred_bpb:9.5f} | {emp_fisher:12.5f} | {emp_unif:11.5f} | {active_frac*100:7.1f}% | {avg_bpw:7.3f}", flush=True)
        curve_fisher.append({
            "mbits": mb, "pred_bpb": round(pred_bpb, 6), "emp_fisher_bpb": round(emp_fisher, 6),
            "emp_uniform_bpb": round(emp_unif, 6), "active_frac": round(active_frac, 4), "avg_bpw": round(avg_bpw, 4)
        })

    # Restore clean weights
    with torch.no_grad():
        for name in names:
            param_dict[name].copy_(orig_weights[name].to(device))

    # 5. Per-tensor bit breakdown at Sky130 9.44 Mbit
    theta_944 = solve_waterfilling_theta(FS2_cal, 9.44e6)
    tensor_breakdown = []
    off = 0
    for name, shape, numel in shapes:
        fs2_t = FS2_cal[off : off + numel]
        mask = fs2_t > theta_944
        bits_t = 0.5 * float(np.sum(np.log2(fs2_t[mask] / theta_944))) if np.any(mask) else 0.0
        active_t = float(np.mean(mask))
        tensor_breakdown.append({
            "name": name, "numel": numel, "mbits": round(bits_t / 1e6, 4),
            "avg_bpw": round(bits_t / numel, 3), "active_frac": round(active_t, 4)
        })
        off += numel

    # Group summary (embeddings vs attn vs ffn vs norm)
    groups = {"tok_embeddings": [0, 0.0], "attention": [0, 0.0], "feed_forward": [0, 0.0], "norms": [0, 0.0]}
    for tb in tensor_breakdown:
        if "tok_embeddings" in tb["name"] or "output" in tb["name"]:
            g = "tok_embeddings"
        elif "attention." in tb["name"]:
            g = "attention"
        elif "feed_forward" in tb["name"]:
            g = "feed_forward"
        else:
            g = "norms"
        groups[g][0] += tb["numel"]
        groups[g][1] += tb["mbits"]

    print(f"\n[{model_name}] Per-Group Allocation at 9.44 Mbit (Sky130 72-ROM Budget):", flush=True)
    for g, (cnt, mb) in groups.items():
        print(f"  {g:16s}: {cnt/1e6:6.2f}M params -> {mb:6.3f} Mbit ({mb*1e6/max(1,cnt):.3f} avg bpw)", flush=True)

    # 6. SVD Spectral Redundancy Check on 2D matrices (how much extra rate linear correlation saves)
    # Effective Gaussian entropy reduction via PCA/SVD: 0.5 * sum log2(s_k^2 / mean(s^2)) per row
    svd_stats = []
    total_2d_params = 0
    total_svd_saving_bits = 0.0
    for name, w in orig_weights.items():
        if w.ndim == 2 and "tok_embeddings" not in name and "output" not in name:
            W = w.float().to(device)
            s = torch.linalg.svdvals(W).cpu().numpy()
            s2 = s ** 2 + 1e-12
            # Spectral entropy / effective rank
            p_s = s2 / s2.sum()
            eff_rank = float(np.exp(-np.sum(p_s * np.log(p_s))))
            full_rank = len(s)
            # Differential entropy gain of correlated Gaussian vs isotropic Gaussian of same variance:
            # 0.5 * (max(m,n)) * sum_k log2(mean(s2) / s2_k) -> positive means compressible via SVD!
            m, n = W.shape
            mean_s2 = np.mean(s2)
            # Bits saved per element by whitening along smaller dim
            bits_saved_per_elem = 0.5 * float(np.mean(np.log2(mean_s2 / s2)))
            svd_stats.append({
                "name": name, "shape": list(W.shape), "full_rank": full_rank,
                "eff_rank": round(eff_rank, 1), "eff_rank_ratio": round(eff_rank / full_rank, 3),
                "svd_bits_saved_per_weight": round(bits_saved_per_elem, 3)
            })
            total_2d_params += W.numel()
            total_svd_saving_bits += bits_saved_per_elem * W.numel()

    avg_svd_save = total_svd_saving_bits / max(1, total_2d_params)
    print(f"\n[{model_name}] SVD Spectral Redundancy (non-embedding 2D weights, {total_2d_params/1e6:.2f}M params):", flush=True)
    print(f"  Avg effective rank ratio: {np.mean([x['eff_rank_ratio'] for x in svd_stats]):.3f} | "
          f"Linear correlation saving: {avg_svd_save:.3f} bits/weight ({total_svd_saving_bits/1e6:.2f} Mbit total)", flush=True)

    # Find exact Mbits needed for 0.400 BPB (by log-linear interpolation on empirical Fisher curve)
    mbits_for_040 = None
    for i in range(len(curve_fisher) - 1):
        a, b = curve_fisher[i], curve_fisher[i + 1]
        if a["emp_fisher_bpb"] >= 0.40 >= b["emp_fisher_bpb"]:
            t = (0.40 - b["emp_fisher_bpb"]) / max(1e-9, a["emp_fisher_bpb"] - b["emp_fisher_bpb"])
            mbits_for_040 = round(math.exp(math.log(b["mbits"]) + t * (math.log(a["mbits"]) - math.log(b["mbits"]))), 2)
            break

    print(f"\n>>> [{model_name}] SHANNON FISHER FLOOR FOR 0.400 BPB: {mbits_for_040} Mbit <<<", flush=True)

    return {
        "model_name": model_name,
        "n_params": n_params,
        "base_canon_v2_bpb": round(base_bpb, 6),
        "hessian_gamma": round(gamma, 4),
        "mbits_for_040_bpb": mbits_for_040,
        "rd_curve": curve_fisher,
        "group_alloc_944mbit": {g: {"params": cnt, "mbits": round(mb, 4), "avg_bpw": round(mb * 1e6 / max(1, cnt), 3)} for g, (cnt, mb) in groups.items()},
        "svd_avg_bits_saved_per_weight": round(avg_svd_save, 4),
        "svd_total_mbits_saved": round(total_svd_saving_bits / 1e6, 3),
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[fisher_rd] Device: {torch.cuda.get_device_name(0) if device=='cuda' else 'cpu'}", flush=True)
    tokens, val_bytes, bytes_per_tok = load_canonical_v2_valid_llama()

    results = {}
    for name in ["stories15M", "stories42M"]:
        results[name] = analyze_model(name, tokens, val_bytes, bytes_per_tok, device)

    out_dir = Path("work/fisher_rd")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "fisher_rd_results.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved results to {out_dir / 'fisher_rd_results.json'}", flush=True)


if __name__ == "__main__":
    main()
