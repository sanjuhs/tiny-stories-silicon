"""Fast, Checkpoint-Safe Direct-V2-GPT4 Runner for Arm A (True Per-Layer MLA 70 ROM) & Arm B (True 64-ROM 28M Hypernet).

Skips the 2-hour teacher pass (W14/W16 proved KD only substitutes for ~2x tokens, and dropping
the teacher forward pass makes L4 training ~2x faster -> more tokens in the same wall time!).
"""

import argparse
import gc
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from data_utils import RandomBatchLoader, sample_story
from model import evaluate_bpb
from run_true_mla_study import HyperTrue64ROM28M, TrueMLADirect2Bit70ROM
from run_v2_sub04_push import prepare_full_v2_gpt4


def run_arm(arm: str, steps: int = 36000, bs: int = 64, seq_len: int = 256, lr_max: float = 1.5e-3):
    device = "cuda"
    print(f"[fast-mla] GPU: {torch.cuda.get_device_name(0)} | arm={arm} | steps={steps} | bs={bs} | seq_len={seq_len}", flush=True)
    tok_path, train_bin, val_bin, meta = prepare_full_v2_gpt4()
    tokenizer = Tokenizer.from_file(str(tok_path))
    val_tokens = torch.from_numpy(np.load(val_bin).astype(np.int64))

    if arm == "armA":
        name = "armA_true_mla_direct2bit_70rom"
        model = TrueMLADirect2Bit70ROM(vocab_size=2048).to(device)
    elif arm == "armB":
        name = "armB_hyper_true64rom_28M"
        model = HyperTrue64ROM28M(vocab_size=2048).to(device)
    else:
        raise ValueError(f"Unknown arm {arm}")

    n_stored = sum(p.numel() for p in model.parameters())
    out_dir = Path("work/true_mla_fast") / name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "metrics.jsonl"

    print(f"[{name}] stored_params={n_stored/1e6:.2f}M | total_tokens={steps*bs*seq_len/1e6:.1f}M", flush=True)
    compiled = torch.compile(model)
    loader = RandomBatchLoader(train_bin, seq_len=seq_len, batch_size=bs, seed=2026)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.05)

    best_bpb = 999.0
    t0 = time.time()
    warmup = 500
    for step in range(1, steps + 1):
        if step < warmup:
            lr = lr_max * step / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            lr = lr_max * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        xb, yb = loader.next_batch(device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = compiled(xb)
            loss = F.cross_entropy(logits.view(-1, 2048), yb.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 1500 == 0 or step == 1:
            print(f"[{name}] step {step:5d}/{steps} | loss {loss.item():.4f} | lr {lr:.2e} | {time.time()-t0:.0f}s", flush=True)
        if step % 3000 == 0 or step == steps:
            bpb = evaluate_bpb(model, val_tokens, meta["val_bytes"], seq_len=seq_len, batch_size=bs, device=device)
            rec = {"step": step, "tokens_M": round(step * bs * seq_len / 1e6, 2), "canon_v2_bpb": round(bpb, 6), "loss": round(loss.item(), 5), "elapsed_s": round(time.time() - t0, 1)}
            with log_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"  >>> EVAL [{name}] step {step}: CANON V2-GPT4 BPB = {bpb:.6f} (best {min(best_bpb, bpb):.6f})", flush=True)
            if bpb < best_bpb:
                best_bpb = bpb
                torch.save({"model": model.state_dict(), "canon_v2_bpb": bpb, "step": step, "stored_params": n_stored}, out_dir / "student_best.pt")

    story = sample_story(model, tokenizer, device=device)
    (out_dir / "sample_story.txt").write_text(story)
    (out_dir / "summary.json").write_text(json.dumps({"name": name, "stored_params": n_stored, "best_canon_v2_bpb": round(best_bpb, 6), "tokens_M": round(steps * bs * seq_len / 1e6, 2)}, indent=2))
    print(f"\nDONE [{name}] Best CANON V2-GPT4 BPB = {best_bpb:.6f}\nSample:\n{story}\n", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arm", type=str, required=True, choices=["armA", "armB"])
    p.add_argument("--steps", type=int, default=36000)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--lr", type=float, default=1.5e-3)
    args = p.parse_args()
    run_arm(args.arm, steps=args.steps, bs=args.bs, lr_max=args.lr)
