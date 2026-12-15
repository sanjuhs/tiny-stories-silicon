"""Sub-0.40 BPB Push on Canonical TinyStoriesV2-GPT4:
  1. Stage 0: Train 40M V=2048 Transformer Teacher on FULL TinyStoriesV2-GPT4 (2.1M stories) -> <= 0.36 BPB
  2. Arm 1 (Direct 2-Bit Ultimate Champion): 72-ROM ChampMLA + Learned 2-Bit + FWHT + Suffix-Copy + INT4 Engram
  3. Arm 2 (67M-Effective Native Hypernetwork): 16-layer d=512 FFN=2048 HyperCore+Diag MLA inside ~70 ROM banks!

All evaluated on the EXACT canonical 5,000-story TinyStoriesV2-GPT4-valid split (stories 10,000:15,000).
"""

import gc
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from data_utils import RandomBatchLoader, sample_story
from hyper_wave3 import ChampMLABlock
from model import CausalSuffixCopyGate, RMSNorm, TeacherTransformer, apply_rope, evaluate_bpb
from quant_codecs import QuantLinear, quantize_int4_row
from wave2_ideas import fwht


# ---------------------------------------------------------------------------
# Arm 1: Ultimate 72-ROM Direct Champion (MLA + Learned 2-Bit + FWHT + Suffix-Copy + INT4 Engram)
# ---------------------------------------------------------------------------

class UltimateChampMLAEngram(nn.Module):
    """Combines ALL 5 proven overnight winners inside 72 ROM banks / 5 SRAM banks (5.27 mm² macros)."""

    def __init__(self, vocab_size: int = 2048, vocab_rank: int = 128, d_model: int = 256,
                 n_heads: int = 16, d_ffn: int = 960, n_layers: int = 5, d_lat: int = 32,
                 ctx_len: int = 256, engram_entries: int = 4096, engram_dim: int = 16, max_seq_len: int = 512):
        super().__init__()
        self.engram_entries = engram_entries
        self.vocab_table = nn.Parameter(torch.randn(vocab_size, vocab_rank) * 0.02)
        self.in_proj = nn.Linear(vocab_rank, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, vocab_rank, bias=False)

        # INT4 Engram hashed bigram table (only ~2 ROM banks, beat LoRA in Stage 1!)
        self.engram_table = nn.Parameter(torch.randn(engram_entries, engram_dim) * 0.02)
        self.engram_proj = nn.Linear(engram_dim, d_model, bias=False)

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

        prev = F.pad(idx[:, :-1], (1, 0), value=0)
        h_idx = ((idx * 1315423911 + prev * 2654435761) & 0x7FFFFFFF) % self.engram_entries
        x = x + self.engram_proj(F.embedding(h_idx, quantize_int4_row(self.engram_table)))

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
# Arm 2: 67M-Effective Native Hypernetwork (16L d=512 FFN=2048 inside ~70 ROM banks!)
# ---------------------------------------------------------------------------

class HyperDiagCoreLinear(nn.Module):
    """Fused high-rank hypernetwork: y = s_out[l] * (U @ (C_l @ (V @ (s_in[l] * x)))).

    Adding per-layer input/output diagonal scales (s_in, s_out) breaks cross-layer
    subspace bottlenecks for <0.5% extra ROM while keeping fused compute fast!
    """

    def __init__(self, in_dim: int, out_dim: int, rank: int, n_layers: int, code_dim: int = 24):
        super().__init__()
        self.rank = rank
        self.U = nn.Parameter(torch.randn(out_dim, rank) * (1.0 / math.sqrt(rank)))
        self.V = nn.Parameter(torch.randn(rank, in_dim) * (1.0 / math.sqrt(in_dim)))
        self.s_in = nn.Parameter(torch.ones(n_layers, 1, 1, in_dim))
        self.s_out = nn.Parameter(torch.ones(n_layers, 1, 1, out_dim))
        self.z = nn.Parameter(torch.randn(n_layers, code_dim) * 0.5)
        self.h1 = nn.Linear(code_dim, 64)
        self.h2 = nn.Linear(64, rank * rank)
        nn.init.normal_(self.h2.weight, std=0.015)
        nn.init.zeros_(self.h2.bias)

    def forward(self, x: torch.Tensor, layer_idx: int) -> torch.Tensor:
        u_q = quantize_int4_row(self.U).to(x.dtype)
        v_q = quantize_int4_row(self.V).to(x.dtype)
        core = self.h2(F.gelu(self.h1(self.z[layer_idx]))).view(self.rank, self.rank).to(x.dtype)
        core = core + torch.eye(self.rank, device=x.device, dtype=x.dtype) * 0.5
        mid = F.linear(x * self.s_in[layer_idx].to(x.dtype), v_q)
        mid = F.linear(mid, core)
        return F.linear(mid, u_q) * self.s_out[layer_idx].to(x.dtype)


class Hyper67MMLALM(nn.Module):
    """16-layer d=512 FFN=2048 (~67M effective dense params!) Cross-Layer MLA Hypernetwork
    stored in ~70 ROM banks + 6 SRAM banks!"""

    def __init__(self, vocab_size: int = 2048, vocab_rank: int = 128, d_model: int = 512,
                 n_heads: int = 16, d_ffn: int = 2048, n_layers: int = 16,
                 d_lat: int = 48, ctx_len: int = 256, max_seq_len: int = 512):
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

        # High-rank fused hypernetwork generators across ALL 16 layers!
        self.q_hyp = HyperDiagCoreLinear(d_model, d_model, rank=128, n_layers=n_layers)
        self.uk_hyp = HyperDiagCoreLinear(d_lat, d_model, rank=48, n_layers=n_layers)
        self.uv_hyp = HyperDiagCoreLinear(d_lat, d_model, rank=48, n_layers=n_layers)
        self.o_hyp = HyperDiagCoreLinear(d_model, d_model, rank=128, n_layers=n_layers)
        self.ffn_k_hyp = HyperDiagCoreLinear(d_model, d_ffn, rank=192, n_layers=n_layers)
        self.ffn_v_hyp = HyperDiagCoreLinear(d_ffn, d_model, rank=192, n_layers=n_layers)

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
# Full TinyStoriesV2-GPT4 Dataset (ALL 2.1M stories!)
# ---------------------------------------------------------------------------

def prepare_full_v2_gpt4(data_dir: str = "work/data_v2_full", vocab_size: int = 2048):
    base = Path(data_dir)
    base.mkdir(parents=True, exist_ok=True)
    tok_path = base / f"bpe_v2_{vocab_size}.json"
    train_bin = base / f"train_v2_full_{vocab_size}.npy"
    val_bin = base / f"val_v2_canon_{vocab_size}.npy"
    meta_path = base / f"meta_v2_full_{vocab_size}.json"

    if tok_path.exists() and train_bin.exists() and val_bin.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        print(f"[v2-full] Reusing cached FULL V2-GPT4 ({meta['train_tokens']:,} train tok, {meta['val_bytes']:,} canon val B)", flush=True)
        return tok_path, train_bin, val_bin, meta

    print("[v2-full] Downloading FULL TinyStoriesV2-GPT4-train.txt & valid.txt...", flush=True)
    tr_file = hf_hub_download(repo_id="roneneldan/TinyStories", filename="TinyStoriesV2-GPT4-train.txt", repo_type="dataset")
    va_file = hf_hub_download(repo_id="roneneldan/TinyStories", filename="TinyStoriesV2-GPT4-valid.txt", repo_type="dataset")

    raw_tr = Path(tr_file).read_text(encoding="utf-8")
    tr_stories = [s.strip() for s in raw_tr.split("<|endoftext|>") if s.strip()]
    del raw_tr
    raw_va = Path(va_file).read_text(encoding="utf-8")
    va_stories = [s.strip() for s in raw_va.split("<|endoftext|>") if s.strip()][10_000:15_000]
    del raw_va

    if not tok_path.exists():
        print(f"[v2-full] Training V={vocab_size} byte-level BPE tokenizer on V2-GPT4...", flush=True)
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

    print(f"[v2-full] Encoding ALL {len(tr_stories):,} V2-GPT4 train stories & {len(va_stories):,} canon val stories...", flush=True)
    tr_arr, tr_b = _enc(tr_stories)
    va_arr, va_b = _enc(va_stories)
    np.save(train_bin, tr_arr)
    np.save(val_bin, va_arr)
    meta = {
        "vocab_size": vocab_size,
        "train_stories": len(tr_stories),
        "train_tokens": int(len(tr_arr)),
        "train_bytes": int(tr_b),
        "val_stories": len(va_stories),
        "val_tokens": int(len(va_arr)),
        "val_bytes": int(va_b),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[v2-full] Cached FULL V2-GPT4: {len(tr_arr):,} train tokens ({len(tr_stories):,} stories), {va_b:,} val bytes", flush=True)
    return tok_path, train_bin, val_bin, meta


def main():
    device = "cuda"
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[sub04] Running on GPU: {gpu_name}", flush=True)
    out_root = Path("work/sub04_push")
    out_root.mkdir(parents=True, exist_ok=True)
    sum_path = out_root / "summary.json"
    summary = {"gpu": gpu_name}

    tok_path, train_bin, val_bin, meta = prepare_full_v2_gpt4()
    tokenizer = Tokenizer.from_file(str(tok_path))
    val_tokens = torch.from_numpy(np.load(val_bin).astype(np.int64))

    # Scale batch size cleanly for A100/H100 vs L4
    is_big_gpu = ("A100" in gpu_name) or ("H100" in gpu_name)
    t_bs = 64 if is_big_gpu else 32
    t_steps = 20000 if is_big_gpu else 24000  # ~655M tok on A100 (~30 min) or ~393M tok on L4 (~65 min)
    s_bs = 128 if is_big_gpu else 64
    s_steps = 30000 if is_big_gpu else 28000  # ~983M tok on A100 (~50 min) or ~459M tok on L4 (~95 min)

    # ------------------------------------------------------------------
    # 1. Stage 0: Train <= 0.36 BPB V=2048 40M Teacher from scratch on FULL V2-GPT4
    # ------------------------------------------------------------------
    print("=" * 72, flush=True)
    print(f"STAGE 0: 40M V=2048 Teacher on FULL V2-GPT4 ({t_steps} steps x bs={t_bs} x 512 = {t_steps*t_bs*512/1e6:.0f}M tok)", flush=True)
    print("=" * 72, flush=True)
    t_dir = out_root / "teacher_v2_full"
    t_dir.mkdir(parents=True, exist_ok=True)
    t_log = t_dir / "metrics.jsonl"

    teacher = TeacherTransformer(vocab_size=2048, d_model=512, n_layers=12, n_heads=8, d_ffn=1408, max_seq_len=512).to(device)
    train_t = torch.compile(teacher)
    loader_t = RandomBatchLoader(train_bin, seq_len=512, batch_size=t_bs, seed=101)
    lr_t = 1.0e-3
    opt_t = torch.optim.AdamW(teacher.parameters(), lr=lr_t, betas=(0.9, 0.95), weight_decay=0.1)

    best_t = 999.0
    t0 = time.time()
    for step in range(1, t_steps + 1):
        if step < 400:
            lr = lr_t * step / 400
        else:
            prog = (step - 400) / max(1, t_steps - 400)
            lr = lr_t * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt_t.param_groups:
            pg["lr"] = lr
        xb, yb = loader_t.next_batch(device)
        opt_t.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(train_t(xb).view(-1, 2048), yb.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
        opt_t.step()

        if step % 1000 == 0 or step == 1:
            print(f"[teacher_v2_full] step {step:5d}/{t_steps} | loss {loss.item():.4f} | {time.time()-t0:.0f}s", flush=True)
        if step % 2000 == 0 or step == t_steps:
            bpb = evaluate_bpb(teacher, val_tokens, meta["val_bytes"], seq_len=512, batch_size=t_bs, device=device)
            with t_log.open("a") as f:
                f.write(json.dumps({"step": step, "tokens_M": round(step * t_bs * 512 / 1e6, 2), "canon_v2_bpb": round(bpb, 6), "elapsed_s": round(time.time() - t0, 1)}) + "\n")
            print(f"  >>> EVAL [teacher_v2_full] step {step}: CANON V2-GPT4 BPB = {bpb:.6f} (best {min(best_t, bpb):.6f})", flush=True)
            if bpb < best_t:
                best_t = bpb
                torch.save({"model": teacher.state_dict(), "canon_v2_bpb": bpb, "step": step}, t_dir / "teacher_best.pt")

    (t_dir / "sample_story.txt").write_text(sample_story(teacher, tokenizer, device=device))
    summary["teacher_v2_full_bpb"] = round(best_t, 6)
    sum_path.write_text(json.dumps(summary, indent=2))

    teacher.load_state_dict(torch.load(t_dir / "teacher_best.pt", map_location=device, weights_only=True)["model"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    del train_t, opt_t
    gc.collect()
    torch.cuda.empty_cache()

    def _train_arm(arm_name: str, model: nn.Module, steps: int, bs: int, lr_max: float = 1.5e-3):
        print("=" * 72, flush=True)
        print(f"ARM [{arm_name}]: {sum(p.numel() for p in model.parameters())/1e6:.2f}M stored params | {steps} steps x bs={bs} x 256 = {steps*bs*256/1e6:.0f}M tok", flush=True)
        print("=" * 72, flush=True)
        d = out_root / arm_name
        d.mkdir(parents=True, exist_ok=True)
        log = d / "metrics.jsonl"
        model = model.to(device)
        compiled = torch.compile(model)
        loader = RandomBatchLoader(train_bin, seq_len=256, batch_size=bs, seed=2026)
        opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.05)
        best = 999.0
        t0 = time.time()
        kd_temp, kd_weight = 1.5, 0.5
        for step in range(1, steps + 1):
            if step < 400:
                lr = lr_max * step / 400
            else:
                prog = (step - 400) / max(1, steps - 400)
                lr = lr_max * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr
            xb, yb = loader.next_batch(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = compiled(xb)
                ce = F.cross_entropy(logits.view(-1, 2048), yb.view(-1))
                with torch.no_grad():
                    t_logits = teacher(xb)
                kl = F.kl_div(
                    F.log_softmax(logits / kd_temp, dim=-1),
                    F.softmax(t_logits / kd_temp, dim=-1),
                    reduction="batchmean",
                ) * (kd_temp * kd_temp) / 256
                loss = (1.0 - kd_weight) * ce + kd_weight * kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step % 1000 == 0 or step == 1:
                print(f"[{arm_name}] step {step:5d}/{steps} | ce {ce.item():.4f} | kl {kl.item():.4f} | {time.time()-t0:.0f}s", flush=True)
            if step % 2000 == 0 or step == steps:
                bpb = evaluate_bpb(model, val_tokens, meta["val_bytes"], seq_len=256, batch_size=bs, device=device)
                with log.open("a") as f:
                    f.write(json.dumps({"step": step, "tokens_M": round(step * bs * 256 / 1e6, 2), "canon_v2_bpb": round(bpb, 6), "ce": round(ce.item(), 5), "kl": round(kl.item(), 5), "elapsed_s": round(time.time() - t0, 1)}) + "\n")
                print(f"  >>> EVAL [{arm_name}] step {step}: CANON V2-GPT4 BPB = {bpb:.6f} (best {min(best, bpb):.6f})", flush=True)
                if bpb < best:
                    best = bpb
                    torch.save({"model": model.state_dict(), "canon_v2_bpb": bpb, "step": step}, d / "student_best.pt")
        story = sample_story(model, tokenizer, device=device)
        (d / "sample_story.txt").write_text(story)
        print(f"\n[{arm_name}] Best CANON V2-GPT4 BPB = {best:.6f}\nSample:\n{story}\n", flush=True)
        del compiled, model, opt
        gc.collect()
        torch.cuda.empty_cache()
        return best

    # 2. Arm 1: Ultimate 72-ROM Direct Champion (MLA + Learned 2-Bit + FWHT + Suffix-Copy + INT4 Engram)
    summary["arm1_champ_mla_engram_72rom"] = round(_train_arm("arm1_champ_mla_engram_72rom", UltimateChampMLAEngram(vocab_size=2048), s_steps, s_bs, lr_max=1.5e-3), 6)
    sum_path.write_text(json.dumps(summary, indent=2))

    # 3. Arm 2: 67M-Effective Native Hypernetwork (16L d=512 FFN=2048 HyperDiagCore MLA inside ~70 ROM banks!)
    summary["arm2_hyper67M_diagcore_70rom"] = round(_train_arm("arm2_hyper67M_diagcore_70rom", Hyper67MMLALM(vocab_size=2048), s_steps, s_bs // 2 if not is_big_gpu else s_bs, lr_max=1.2e-3), 6)
    sum_path.write_text(json.dumps(summary, indent=2))

    print("\nSUB-0.40 PUSH COMPLETE!\n" + json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
