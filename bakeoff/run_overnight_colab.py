"""Overnight Wave 3 (Native Hypernetworks + Champ MLA+FWHT) + Stage 2 Full-Scale Push."""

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
from hyper_wave3 import (
    ChampMLAFWHTLM,
    LoopedMLALoRAFWHTLM,
    MonarchINT4MLALM,
    NativeHyperCoreMLALM,
    NativeTileGenMLALM,
)
from model import TeacherTransformer, evaluate_bpb


def _clear():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def continue_teacher_v2048(extra_steps: int = 8000, batch_size: int = 32, seq_len: int = 512):
    """Continue 40M Transformer V=2048 teacher from 49M -> ~180M tokens (pushes toward ~0.42 BPB)."""
    device = "cuda"
    out = Path("work/stage0/transformer_v2048_long")
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "metrics.jsonl"

    tok_path, train_bin, val_bin, meta = prepare_tinystories(out_dir="work/data", vocab_size=2048, max_train_stories=800_000)
    tokenizer = Tokenizer.from_file(str(tok_path))
    val_tokens = torch.from_numpy(np.load(val_bin).astype(np.int64))
    loader = RandomBatchLoader(train_bin, seq_len=seq_len, batch_size=batch_size, seed=777)

    model = TeacherTransformer(vocab_size=2048, d_model=512, n_layers=12, n_heads=8, d_ffn=1408, max_seq_len=seq_len).to(device)
    base_ckpt = Path("work/stage0/transformer_v2048/teacher_best.pt")
    if base_ckpt.exists():
        ck = torch.load(base_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"])
        print(f"[overnight] Warm-started V=2048 teacher from {ck['val_bpb']:.6f} BPB", flush=True)

    train_model = torch.compile(model)
    lr = 4e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    best_bpb = 999.0
    t0 = time.time()

    for step in range(1, extra_steps + 1):
        prog = step / extra_steps
        cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        xb, yb = loader.next_batch(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = train_model(xb)
            loss = F.cross_entropy(logits.view(-1, 2048), yb.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 200 == 0 or step == 1:
            print(f"[teacher_long] step {step:5d}/{extra_steps} | loss {loss.item():.4f} | {time.time()-t0:.0f}s", flush=True)
        if step % 800 == 0 or step == extra_steps:
            val_bpb = evaluate_bpb(model, val_tokens, meta["val_bytes"], seq_len=seq_len, batch_size=batch_size, device=device)
            rec = {"step": 3000 + step, "tokens_M": round((3000 + step) * batch_size * seq_len / 1e6, 2), "val_bpb": round(val_bpb, 6), "elapsed_s": round(time.time() - t0, 1)}
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"  >>> EVAL [teacher_long] step {step}: val_bpb = {val_bpb:.6f} (best {min(best_bpb, val_bpb):.6f})", flush=True)
            if val_bpb < best_bpb:
                best_bpb = val_bpb
                torch.save({"model": model.state_dict(), "arch": "transformer", "vocab_size": 2048, "val_bpb": val_bpb, "step": 3000 + step}, out / "teacher_best.pt")

    story = sample_story(model, tokenizer, device=device)
    (out / "sample_story.txt").write_text(story)
    return best_bpb, str(out / "teacher_best.pt")


def run_model(name: str, model: torch.nn.Module, teacher_ckpt: str, steps: int = 2000,
              batch_size: int = 64, seq_len: int = 256, lr: float = 1.2e-3, eval_every: int = 250,
              out_root: str = "work/wave3"):
    device = "cuda"
    run_dir = Path(out_root) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "metrics.jsonl"

    tok_path, train_bin, val_bin, meta = prepare_tinystories(out_dir="work/data", vocab_size=2048)
    tokenizer = Tokenizer.from_file(str(tok_path))
    val_tokens = torch.from_numpy(np.load(val_bin).astype(np.int64))
    loader = RandomBatchLoader(train_bin, seq_len=seq_len, batch_size=batch_size, seed=2026)

    ck = torch.load(teacher_ckpt, map_location=device, weights_only=True)
    teacher = TeacherTransformer(vocab_size=2048, d_model=512, n_layers=12, n_heads=8, d_ffn=1408, max_seq_len=512).to(device)
    teacher.load_state_dict(ck["model"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    model = model.to(device)
    n_p = sum(p.numel() for p in model.parameters())
    print(f"[{name}] {n_p/1e6:.2f}M stored params | teacher={ck['val_bpb']:.4f} BPB | steps={steps}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    best_bpb = 999.0
    t0 = time.time()
    warmup = max(150, steps // 15)
    kd_temp, kd_weight = 1.5, 0.5

    for step in range(1, steps + 1):
        if step < warmup:
            cur_lr = lr * step / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        xb, yb = loader.next_batch(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(xb)
            ce_loss = F.cross_entropy(logits.view(-1, 2048), yb.view(-1))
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

        if step % 200 == 0 or step == 1:
            print(f"[{name}] step {step:5d}/{steps} | ce {ce_loss.item():.4f} | kl {kl_loss.item():.4f} | {time.time()-t0:.0f}s", flush=True)

        if step % eval_every == 0 or step == steps:
            val_bpb = evaluate_bpb(model, val_tokens, meta["val_bytes"], seq_len=seq_len, batch_size=batch_size, device=device)
            rec = {"candidate": name, "step": step, "tokens_M": round(step * batch_size * seq_len / 1e6, 2), "val_bpb": round(val_bpb, 6), "ce_loss": round(ce_loss.item(), 5), "kl_loss": round(kl_loss.item(), 5), "elapsed_s": round(time.time() - t0, 1)}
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
    summary_path = Path("work/overnight_summary.json")
    summary = {"wave3_screen": {}, "stage2_champion": {}}
    base_teacher = "work/stage0/transformer_v2048/teacher_best.pt"

    print("=" * 72, flush=True)
    print("PHASE A: Wave 3 Screening (5 Wild Architectures @ 32.8M tok, <= 72 ROM / <= 8 SRAM)", flush=True)
    print("=" * 72, flush=True)

    factories = {
        "champ_mla_fwht": lambda: ChampMLAFWHTLM(vocab_size=2048),
        "looped_mla_9p_lora_fwht": lambda: LoopedMLALoRAFWHTLM(vocab_size=2048),
        "monarch_int4_mla_8L": lambda: MonarchINT4MLALM(vocab_size=2048),
        "hyper_shared_core_20M": lambda: NativeHyperCoreMLALM(vocab_size=2048),
        "hyper_tile_gen_10M": lambda: NativeTileGenMLALM(vocab_size=2048),
    }
    for name, fn in factories.items():
        bpb = run_model(name, fn(), base_teacher, steps=2000, eval_every=250, out_root="work/wave3")
        summary["wave3_screen"][name] = round(bpb, 6)
        summary_path.write_text(json.dumps(summary, indent=2))
        _clear()

    print("=" * 72, flush=True)
    print("PHASE B: Scaling Stage 0 V=2048 40M Teacher (+12,000 steps -> ~245M tokens)", flush=True)
    print("=" * 72, flush=True)
    t_bpb, strong_teacher = continue_teacher_v2048(extra_steps=12000)
    summary["strong_teacher_v2048"] = round(t_bpb, 6)
    summary_path.write_text(json.dumps(summary, indent=2))
    _clear()

    # Pick the #1 overall winner AND the #1 Hypernetwork/Exotic runner-up!
    ranked = sorted(summary["wave3_screen"].items(), key=lambda kv: kv[1])
    winner = ranked[0][0]
    runner_up = next((k for k, _ in ranked[1:] if "hyper" in k or "monarch" in k or "looped" in k), ranked[1][0])

    print("=" * 72, flush=True)
    print(f"PHASE C: Stage 2 Full-Scale Champion Push — {winner} (20,000 steps = ~328M tokens!)", flush=True)
    print("=" * 72, flush=True)

    final_bpb = run_model(
        f"champion_{winner}_328M",
        factories[winner](),
        strong_teacher,
        steps=20000,
        batch_size=64,
        seq_len=256,
        lr=1.0e-3,
        eval_every=1000,
        out_root="work/stage2",
    )
    summary["stage2_champion"] = {"winner": winner, "val_bpb": round(final_bpb, 6)}
    summary_path.write_text(json.dumps(summary, indent=2))
    _clear()

    print("=" * 72, flush=True)
    print(f"PHASE D: Stage 2B Runner-Up / Exotic Push — {runner_up} (12,000 steps = ~200M tokens!)", flush=True)
    print("=" * 72, flush=True)

    ru_bpb = run_model(
        f"runnerup_{runner_up}_200M",
        factories[runner_up](),
        strong_teacher,
        steps=12000,
        batch_size=64,
        seq_len=256,
        lr=1.0e-3,
        eval_every=1000,
        out_root="work/stage2",
    )
    summary["stage2_runnerup"] = {"name": runner_up, "val_bpb": round(ru_bpb, 6)}
    summary_path.write_text(json.dumps(summary, indent=2))
    print("\nOVERNIGHT RUN COMPLETE!\n" + json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
