"""End-to-end Stage 0 + Stage 1 + Wave 2 runner for Colab L4 (with OOM-safe cleanup)."""

import gc
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from data_utils import RandomBatchLoader, prepare_tinystories, sample_story
from model import TeacherTransformer, evaluate_bpb
from train_stage0_teacher import train_teacher
from train_stage1_bakeoff import train_student
from wave2_ideas import Wave2SharedBasisMLALM


def _clear_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def train_wave2(
    name: str,
    use_fwht: bool,
    teacher_ckpt: str,
    vocab_size: int = 2048,
    steps: int = 2000,
    batch_size: int = 32,
    seq_len: int = 512,
    lr: float = 1.2e-3,
    eval_every: int = 250,
    data_dir: str = "work/data",
    out_dir: str = "work/stage1",
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = Path(out_dir) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "metrics.jsonl"

    tok_path, train_bin, val_bin, meta = prepare_tinystories(out_dir=data_dir, vocab_size=vocab_size)
    tokenizer = Tokenizer.from_file(str(tok_path))
    val_tokens = torch.from_numpy(np.load(val_bin).astype(np.int64))
    loader = RandomBatchLoader(train_bin, seq_len=seq_len, batch_size=batch_size, seed=2026)

    ckpt = torch.load(teacher_ckpt, map_location=device, weights_only=True)
    teacher = TeacherTransformer(vocab_size=vocab_size, d_model=512, n_layers=12, n_heads=8, d_ffn=1408, max_seq_len=512).to(device)
    teacher.load_state_dict(ckpt["model"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    model = Wave2SharedBasisMLALM(
        vocab_size=vocab_size, d_model=256, n_heads=16, d_basis=2048, n_layers=6,
        d_lat=32, ctx_len=256, attn_codec="learned_2bit", use_fwht=use_fwht,
        use_suffix_copy=True, max_seq_len=seq_len,
    ).to(device)
    n_p = sum(p.numel() for p in model.parameters())
    print(f"[wave2] {name}: {n_p/1e6:.2f}M unique params (62 ROM banks, 5 SRAM banks, 4.62 mm² macros!)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    best_bpb = 999.0
    t0 = time.time()
    warmup = max(150, steps // 15)
    kd_temp = 1.5
    kd_weight = 0.5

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
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(xb)
            ce_loss = F.cross_entropy(logits.view(-1, vocab_size), yb.view(-1))
            with torch.no_grad():
                t_logits = teacher(xb)
            kl_loss = F.kl_div(
                F.log_softmax(logits / kd_temp, dim=-1),
                F.softmax(t_logits / kd_temp, dim=-1),
                reduction="batchmean",
            ) * (kd_temp * kd_temp) / seq_len
            loss = (1.0 - kd_weight) * ce_loss + kd_weight * kl_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 100 == 0 or step == 1:
            print(f"[{name}] step {step:5d}/{steps} | ce {ce_loss.item():.4f} | kl {kl_loss.item():.4f} | {time.time()-t0:.0f}s", flush=True)

        if step % eval_every == 0 or step == steps:
            val_bpb = evaluate_bpb(model, val_tokens, meta["val_bytes"], seq_len=seq_len, batch_size=batch_size, device=device)
            rec = {"candidate": name, "arch": "wave2_mla_basis", "step": step, "tokens_M": round(step * batch_size * seq_len / 1e6, 2), "val_bpb": round(val_bpb, 6), "ce_loss": round(ce_loss.item(), 5), "kl_loss": round(kl_loss.item(), 5), "elapsed_s": round(time.time() - t0, 1)}
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"  >>> EVAL [{name}] step {step}: val_bpb = {val_bpb:.6f} (best {min(best_bpb, val_bpb):.6f})", flush=True)
            if val_bpb < best_bpb:
                best_bpb = val_bpb
                torch.save({"model": model.state_dict(), "val_bpb": val_bpb, "step": step}, run_dir / "student_best.pt")

    story = sample_story(model, tokenizer, device=device)
    (run_dir / "sample_story.txt").write_text(story)
    print(f"\n[{name}] Best val_bpb={best_bpb:.6f}\nSample:\n{story}\n", flush=True)
    return best_bpb


def main():
    t_start = time.time()
    sum_path = Path("work/summary.json")
    summary = json.loads(sum_path.read_text()) if sum_path.exists() else {"stage0": {}, "stage1": {}}

    print("=" * 72, flush=True)
    print("STAGE 0: Finishing RWKV V=2048 & Transformer V=4096 Teachers", flush=True)
    print("=" * 72, flush=True)

    stage0_plan = [
        ("transformer", 2048, 3000, 32, 512),
        ("transformer", 4096, 3000, 32, 512),
        ("rwkv", 2048, 1500, 64, 256),  # seq_len=256 is 4x faster on L4 & matches chip 256-tok SRAM!
    ]
    for arch, vocab, st, bs, sl in stage0_plan:
        key = f"{arch}_v{vocab}"
        ckpt = Path(f"work/stage0/{key}/teacher_best.pt")
        if ckpt.exists() and key in summary["stage0"]:
            print(f"[skip] {key} already trained ({summary['stage0'][key]} BPB)", flush=True)
            continue
        bpb = train_teacher(
            arch=arch, vocab_size=vocab, steps=st, batch_size=bs, seq_len=sl,
            eval_every=300, data_dir="work/data", out_dir="work/stage0",
            max_train_stories=400_000, compile_model=(arch == "transformer"),
        )
        summary["stage0"][key] = round(bpb, 6)
        sum_path.write_text(json.dumps(summary, indent=2))
        _clear_cuda()

    teacher_ckpt = "work/stage0/transformer_v2048/teacher_best.pt"

    print("=" * 72, flush=True)
    print("STAGE 1 + WAVE 2: 11 Equal-ROM-Budget Chip Candidates (<= 72 ROM, <= 8 SRAM, seq_len=256)", flush=True)
    print("=" * 72, flush=True)

    # First run our two highest-upside Wave-2 & MLA innovations!
    for w2_name, fwht_flag in [("wave2_mla_int4basis_fwht", True), ("wave2_mla_int4basis_nofwht", False)]:
        if w2_name not in summary["stage1"]:
            bpb = train_wave2(w2_name, use_fwht=fwht_flag, teacher_ckpt=teacher_ckpt, steps=2000, batch_size=64, seq_len=256)
            summary["stage1"][w2_name] = round(bpb, 6)
            sum_path.write_text(json.dumps(summary, indent=2))
            _clear_cuda()

    stage1_runs = [
        ("mla_2bit", True),
        ("mla_2bit", False),
        ("fewstate_rwkv_2bit", True),
        ("mixed_twn_int4", True),
        ("learned_2bit", True),
        ("vq_learned_2b", True),
        ("vq_lfsr_1b", True),
        ("looped_lora", True),
        ("looped_engram", True),
    ]
    for cand, use_copy in stage1_runs:
        tag = f"{cand}_{'copy' if use_copy else 'nocopy'}"
        if tag in summary["stage1"]:
            continue
        bpb = train_student(
            candidate=cand, vocab_size=2048, use_suffix_copy=use_copy,
            teacher_ckpt=teacher_ckpt, kd_weight=0.5, steps=2000,
            batch_size=64, seq_len=256, eval_every=250,
            data_dir="work/data", out_dir="work/stage1",
        )
        summary["stage1"][tag] = round(bpb, 6)
        sum_path.write_text(json.dumps(summary, indent=2))
        _clear_cuda()

    summary["total_elapsed_s"] = round(time.time() - t_start, 1)
    sum_path.write_text(json.dumps(summary, indent=2))
    print("\nALL STAGE 0 + STAGE 1 + WAVE 2 COMPLETE!\n" + json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
