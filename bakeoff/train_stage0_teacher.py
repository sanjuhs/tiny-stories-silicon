"""Stage 0: Train ~40M Teachers (Transformer AND RWKV) on V=2048 or V=4096."""

import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from data_utils import RandomBatchLoader, prepare_tinystories, sample_story
from model import TeacherRWKV, TeacherTransformer, evaluate_bpb


def train_teacher(
    arch: str = "transformer",
    vocab_size: int = 2048,
    steps: int = 4000,
    batch_size: int = 32,
    seq_len: int = 512,
    lr: float = 6e-4,
    eval_every: int = 400,
    data_dir: str = "work/data",
    out_dir: str = "work/stage0",
    max_train_stories: int = 500_000,
    compile_model: bool = True,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(out_dir) / f"{arch}_v{vocab_size}"
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "metrics.jsonl"

    tok_path, train_bin, val_bin, meta = prepare_tinystories(
        out_dir=data_dir, vocab_size=vocab_size, max_train_stories=max_train_stories
    )
    tokenizer = Tokenizer.from_file(str(tok_path))
    val_tokens = torch.from_numpy(np.load(val_bin).astype(np.int64))
    loader = RandomBatchLoader(train_bin, seq_len=seq_len, batch_size=batch_size, seed=1337)

    if arch == "transformer":
        model = TeacherTransformer(vocab_size=vocab_size, d_model=512, n_layers=12, n_heads=8, d_ffn=1408, max_seq_len=seq_len).to(device)
    elif arch == "rwkv":
        model = TeacherRWKV(vocab_size=vocab_size, d_model=512, n_layers=12, n_heads=16, d_ffn=1920, max_seq_len=seq_len).to(device)
    else:
        raise ValueError(f"Unknown teacher arch: {arch}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[stage0] Teacher {arch.upper()} V={vocab_size}: {n_params/1e6:.2f}M params on {device}", flush=True)

    train_model = torch.compile(model) if (compile_model and device == "cuda") else model
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)

    best_bpb = 999.0
    t0 = time.time()
    warmup = max(150, steps // 20)

    for step in range(1, steps + 1):
        if step < warmup:
            cur_lr = lr * step / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        xb, yb = loader.next_batch(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.bfloat16):
            logits = train_model(xb)
            loss = F.cross_entropy(logits.view(-1, vocab_size), yb.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 100 == 0 or step == 1:
            tok_seen = step * batch_size * seq_len
            bpb_est = loss.item() / (math.log(2.0) * meta["bytes_per_token_val"])
            print(f"[{arch}_v{vocab_size}] step {step:5d}/{steps} | tok {tok_seen/1e6:6.1f}M | loss {loss.item():.4f} (~{bpb_est:.4f} BPB) | {time.time()-t0:.0f}s", flush=True)

        if step % eval_every == 0 or step == steps:
            val_bpb = evaluate_bpb(model, val_tokens, meta["val_bytes"], seq_len=seq_len, batch_size=batch_size, device=device)
            rec = {
                "arch": arch,
                "vocab_size": vocab_size,
                "step": step,
                "tokens_M": round(step * batch_size * seq_len / 1e6, 2),
                "val_bpb": round(val_bpb, 6),
                "train_loss": round(loss.item(), 5),
                "elapsed_s": round(time.time() - t0, 1),
            }
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"  >>> EVAL [{arch}_v{vocab_size}] step {step}: val_bpb = {val_bpb:.6f} (best {min(best_bpb, val_bpb):.6f})", flush=True)
            if val_bpb < best_bpb:
                best_bpb = val_bpb
                torch.save({"model": model.state_dict(), "arch": arch, "vocab_size": vocab_size, "val_bpb": val_bpb, "step": step}, out / "teacher_best.pt")

    story = sample_story(model, tokenizer, device=device)
    (out / "sample_story.txt").write_text(story)
    print(f"\n[{arch}_v{vocab_size}] Best val_bpb={best_bpb:.6f}\nSample:\n{story}\n", flush=True)
    return best_bpb


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arch", type=str, default="transformer", choices=["transformer", "rwkv"])
    p.add_argument("--vocab-size", type=int, default=2048)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--eval-every", type=int, default=400)
    p.add_argument("--data-dir", type=str, default="work/data")
    p.add_argument("--out-dir", type=str, default="work/stage0")
    p.add_argument("--no-compile", action="store_true")
    args = p.parse_args()
    train_teacher(
        arch=args.arch, vocab_size=args.vocab_size, steps=args.steps,
        batch_size=args.batch_size, seq_len=args.seq_len, lr=args.lr,
        eval_every=args.eval_every, data_dir=args.data_dir, out_dir=args.out_dir,
        compile_model=not args.no_compile,
    )
