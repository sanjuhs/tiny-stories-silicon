"""Stage 1: Equal-ROM-Budget Bakeoff (Cross-Layer MLA vs Few-State RWKV vs Codecs)."""

import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from budget import ChipConfig, estimate_budget
from data_utils import RandomBatchLoader, prepare_tinystories, sample_story
from model import TeacherRWKV, TeacherTransformer, TinyChipLM, evaluate_bpb


def get_candidate(name: str, vocab_size: int = 2048, use_suffix_copy: bool = True) -> ChipConfig:
    presets = {
        "mla_2bit": ChipConfig(
            "mla_2bit", arch="mla", vocab_size=vocab_size, d_model=256, d_ffn=960,
            unique_blocks=5, n_passes=5, mla_latent_dim=32, mla_ctx_len=256, mla_kv_bits=8,
            codec="learned_2bit", use_suffix_copy=use_suffix_copy,
        ),
        "fewstate_rwkv_2bit": ChipConfig(
            "fewstate_rwkv_2bit", arch="rwkv", vocab_size=vocab_size, d_model=256, d_ffn=800,
            unique_blocks=6, n_passes=6, n_tmix_layers=2, codec="learned_2bit", use_suffix_copy=use_suffix_copy,
        ),
        "mixed_twn_int4": ChipConfig(
            "mixed_twn_int4", arch="rwkv", vocab_size=vocab_size, d_model=256, d_ffn=768,
            unique_blocks=4, n_passes=4, codec="mixed_twn_int4", use_suffix_copy=use_suffix_copy,
        ),
        "learned_2bit": ChipConfig(
            "learned_2bit", arch="rwkv", vocab_size=vocab_size, d_model=256, d_ffn=960,
            unique_blocks=4, n_passes=4, codec="learned_2bit", use_suffix_copy=use_suffix_copy,
        ),
        "vq_learned_2b": ChipConfig(
            "vq_learned_2b", arch="rwkv", vocab_size=vocab_size, d_model=256, d_ffn=960,
            unique_blocks=4, n_passes=4, codec="vq_learned_2b", use_suffix_copy=use_suffix_copy,
        ),
        "vq_lfsr_1b": ChipConfig(
            "vq_lfsr_1b", arch="rwkv", vocab_size=vocab_size, d_model=256, d_ffn=960,
            unique_blocks=6, n_passes=6, codec="vq_lfsr_1b", use_suffix_copy=use_suffix_copy,
        ),
        "looped_lora": ChipConfig(
            "looped_lora", arch="rwkv", vocab_size=vocab_size, d_model=256, d_ffn=960,
            unique_blocks=3, n_passes=6, codec="learned_2bit", lora_rank=16, use_suffix_copy=use_suffix_copy,
        ),
        "looped_engram": ChipConfig(
            "looped_engram", arch="rwkv", vocab_size=vocab_size, d_model=256, d_ffn=960,
            unique_blocks=3, n_passes=6, codec="learned_2bit", lora_rank=8,
            engram_entries=4096, use_suffix_copy=use_suffix_copy,
        ),
    }
    if name not in presets:
        raise ValueError(f"Unknown candidate '{name}'. Choose from: {list(presets)}")
    return presets[name]


def train_student(
    candidate: str = "mla_2bit",
    vocab_size: int = 2048,
    use_suffix_copy: bool = True,
    teacher_ckpt: str = "",
    kd_weight: float = 0.5,
    kd_temp: float = 1.5,
    steps: int = 2500,
    batch_size: int = 32,
    seq_len: int = 512,
    lr: float = 1.2e-3,
    eval_every: int = 250,
    data_dir: str = "work/data",
    out_dir: str = "work/stage1",
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = get_candidate(candidate, vocab_size=vocab_size, use_suffix_copy=use_suffix_copy)
    b = estimate_budget(cfg)
    print(f"[stage1] {cfg.name} ({cfg.arch}) | ROM={b['rom_banks']}bk | SRAM={b['sram_banks']}bk | Macro={b['macro_mm2']}mm² | Gate={'PASS' if b['fits_gate'] else 'FAIL'}", flush=True)
    if not b["fits_gate"]:
        raise RuntimeError(f"Candidate {cfg.name} FAILED the Sky130 silicon gate: {b}")

    run_dir = Path(out_dir) / f"{candidate}_v{vocab_size}{'_copy' if use_suffix_copy else '_nocopy'}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "metrics.jsonl"
    (run_dir / "budget.json").write_text(json.dumps(b, indent=2))

    tok_path, train_bin, val_bin, meta = prepare_tinystories(out_dir=data_dir, vocab_size=vocab_size)
    tokenizer = Tokenizer.from_file(str(tok_path))
    val_tokens = torch.from_numpy(np.load(val_bin).astype(np.int64))
    loader = RandomBatchLoader(train_bin, seq_len=seq_len, batch_size=batch_size, seed=2026)

    teacher = None
    if teacher_ckpt and Path(teacher_ckpt).exists():
        ckpt = torch.load(teacher_ckpt, map_location=device, weights_only=True)
        t_arch = ckpt.get("arch", "transformer")
        if t_arch == "rwkv":
            teacher = TeacherRWKV(vocab_size=vocab_size, d_model=512, n_layers=12, n_heads=16, d_ffn=1920, max_seq_len=512).to(device)
        else:
            teacher = TeacherTransformer(vocab_size=vocab_size, d_model=512, n_layers=12, n_heads=8, d_ffn=1408, max_seq_len=512).to(device)
        teacher.load_state_dict(ckpt["model"])
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"[stage1] Loaded {t_arch} teacher ({ckpt.get('val_bpb', '?')} BPB) for KL (w={kd_weight}, T={kd_temp})", flush=True)

    model = TinyChipLM(cfg, max_seq_len=seq_len).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)

    best_bpb = 999.0
    t0 = time.time()
    warmup = max(150, steps // 15)

    for step in range(1, steps + 1):
        if step < warmup:
            cur_lr = lr * step / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        xb, yb = loader.next_batch(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.bfloat16):
            logits = model(xb)
            ce_loss = F.cross_entropy(logits.view(-1, vocab_size), yb.view(-1))
            if teacher is not None:
                with torch.no_grad():
                    t_logits = teacher(xb)
                kl_loss = F.kl_div(
                    F.log_softmax(logits / kd_temp, dim=-1),
                    F.softmax(t_logits / kd_temp, dim=-1),
                    reduction="batchmean",
                ) * (kd_temp * kd_temp) / seq_len
                loss = (1.0 - kd_weight) * ce_loss + kd_weight * kl_loss
            else:
                kl_loss = torch.tensor(0.0, device=device)
                loss = ce_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 100 == 0 or step == 1:
            print(f"[{cfg.name}] step {step:5d}/{steps} | ce {ce_loss.item():.4f} | kl {kl_loss.item():.4f} | {time.time()-t0:.0f}s", flush=True)

        if step % eval_every == 0 or step == steps:
            val_bpb = evaluate_bpb(model, val_tokens, meta["val_bytes"], seq_len=seq_len, batch_size=batch_size, device=device)
            rec = {
                "candidate": cfg.name,
                "arch": cfg.arch,
                "step": step,
                "tokens_M": round(step * batch_size * seq_len / 1e6, 2),
                "val_bpb": round(val_bpb, 6),
                "ce_loss": round(ce_loss.item(), 5),
                "kl_loss": round(kl_loss.item(), 5),
                "elapsed_s": round(time.time() - t0, 1),
            }
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"  >>> EVAL [{cfg.name}] step {step}: val_bpb = {val_bpb:.6f} (best {min(best_bpb, val_bpb):.6f})", flush=True)
            if val_bpb < best_bpb:
                best_bpb = val_bpb
                torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "budget": b, "val_bpb": val_bpb, "step": step}, run_dir / "student_best.pt")

    story = sample_story(model, tokenizer, device=device)
    (run_dir / "sample_story.txt").write_text(story)
    print(f"\n[{cfg.name}] Best val_bpb={best_bpb:.6f}\nSample:\n{story}\n", flush=True)
    return best_bpb


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", type=str, default="mla_2bit")
    p.add_argument("--vocab-size", type=int, default=2048)
    p.add_argument("--no-suffix-copy", action="store_true")
    p.add_argument("--teacher-ckpt", type=str, default="")
    p.add_argument("--kd-weight", type=float, default=0.5)
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--data-dir", type=str, default="work/data")
    p.add_argument("--out-dir", type=str, default="work/stage1")
    args = p.parse_args()
    train_student(
        candidate=args.candidate, vocab_size=args.vocab_size,
        use_suffix_copy=not args.no_suffix_copy, teacher_ckpt=args.teacher_ckpt,
        kd_weight=args.kd_weight, steps=args.steps, batch_size=args.batch_size,
        seq_len=args.seq_len, lr=args.lr, eval_every=args.eval_every,
        data_dir=args.data_dir, out_dir=args.out_dir,
    )
