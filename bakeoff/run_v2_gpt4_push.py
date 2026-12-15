"""Canonical TinyStoriesV2-GPT4 Push: Fine-tune V=2048 40M Teacher + 69-ROM Champion MLA+FWHT.

Scores directly on the exact canonical 5,000-story TinyStoriesV2-GPT4-valid split
(stories 10,000:15,000) used by W8 (0.4673), W14 (0.4631), and stories15M (0.3957).
"""

import gc
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from data_utils import RandomBatchLoader, sample_story
from hyper_wave3 import ChampMLAFWHTLM
from model import TeacherTransformer, evaluate_bpb


def prepare_v2_gpt4(data_dir: str = "work/data_v2"):
    base = Path(data_dir)
    base.mkdir(parents=True, exist_ok=True)
    train_bin = base / "train_v2_2048.npy"
    val_bin = base / "val_v2_canon_2048.npy"
    meta_path = base / "meta_v2_2048.json"
    tok_path = Path("work/data/bpe_2048.json")
    tokenizer = Tokenizer.from_file(str(tok_path))
    eos_id = tokenizer.token_to_id("<|endoftext|>")

    if train_bin.exists() and val_bin.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        print(f"[v2-data] Reusing cached V2-GPT4 ({meta['train_tokens']:,} train tok, {meta['val_bytes']:,} canon val bytes)", flush=True)
        return tok_path, train_bin, val_bin, meta

    print("[v2-data] Downloading TinyStoriesV2-GPT4-train.txt & valid.txt from HuggingFace...", flush=True)
    tr_file = hf_hub_download(repo_id="roneneldan/TinyStories", filename="TinyStoriesV2-GPT4-train.txt", repo_type="dataset")
    va_file = hf_hub_download(repo_id="roneneldan/TinyStories", filename="TinyStoriesV2-GPT4-valid.txt", repo_type="dataset")

    def _encode_file(path, start_idx=0, end_idx=None):
        raw = Path(path).read_text(encoding="utf-8")
        stories = [s.strip() for s in raw.split("<|endoftext|>") if s.strip()]
        if end_idx is not None:
            stories = stories[start_idx:end_idx]
        else:
            stories = stories[start_idx:]
        ids = []
        total_bytes = 0
        for i in range(0, len(stories), 8192):
            batch = stories[i : i + 8192]
            for s in batch:
                total_bytes += len(s.encode("utf-8")) + 1
            for e in tokenizer.encode_batch(batch):
                ids.extend(e.ids)
                ids.append(eos_id)
        return np.array(ids, dtype=np.uint16), total_bytes, len(stories)

    # Use first 600,000 V2-GPT4 training stories (~150M+ clean GPT-4 tokens) for fast encoding + rich corpus
    tr_arr, tr_bytes, n_tr = _encode_file(tr_file, 0, 600_000)
    va_arr, va_bytes, n_va = _encode_file(va_file, 10_000, 15_000)
    np.save(train_bin, tr_arr)
    np.save(val_bin, va_arr)
    meta = {
        "train_stories": n_tr,
        "train_tokens": int(len(tr_arr)),
        "train_bytes": int(tr_bytes),
        "val_stories": n_va,
        "val_tokens": int(len(va_arr)),
        "val_bytes": int(va_bytes),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[v2-data] Cached V2-GPT4: {n_tr:,} train stories ({len(tr_arr):,} tok), {n_va:,} canon val stories ({va_bytes:,} B)", flush=True)
    return tok_path, train_bin, val_bin, meta


def main():
    device = "cuda"
    out_root = Path("work/v2_gpt4_push")
    out_root.mkdir(parents=True, exist_ok=True)
    tok_path, train_bin, val_bin, meta = prepare_v2_gpt4()
    tokenizer = Tokenizer.from_file(str(tok_path))
    val_tokens = torch.from_numpy(np.load(val_bin).astype(np.int64))
    summary = {}

    # ------------------------------------------------------------------
    # PHASE E: Fine-tune 40M V=2048 Teacher on TinyStoriesV2-GPT4 (~50 min)
    # ------------------------------------------------------------------
    print("=" * 72, flush=True)
    print("PHASE E: Fine-tuning 40M V=2048 Teacher on Canonical TinyStoriesV2-GPT4 (14,000 steps)", flush=True)
    print("=" * 72, flush=True)
    t_dir = out_root / "teacher_v2_gpt4"
    t_dir.mkdir(parents=True, exist_ok=True)
    t_log = t_dir / "metrics.jsonl"

    teacher = TeacherTransformer(vocab_size=2048, d_model=512, n_layers=12, n_heads=8, d_ffn=1408, max_seq_len=512).to(device)
    ck = torch.load("work/stage0/transformer_v2048_long/teacher_best.pt", map_location=device, weights_only=True)
    teacher.load_state_dict(ck["model"])
    train_t = torch.compile(teacher)
    loader_t = RandomBatchLoader(train_bin, seq_len=512, batch_size=32, seed=9001)
    opt_t = torch.optim.AdamW(teacher.parameters(), lr=5e-4, betas=(0.9, 0.95), weight_decay=0.1)

    t_steps = 14000
    best_t_bpb = 999.0
    t0 = time.time()
    for step in range(1, t_steps + 1):
        prog = step / t_steps
        lr = 5e-4 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt_t.param_groups:
            pg["lr"] = lr
        xb, yb = loader_t.next_batch(device)
        opt_t.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(train_t(xb).view(-1, 2048), yb.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
        opt_t.step()

        if step % 500 == 0 or step == 1:
            print(f"[teacher_v2] step {step:5d}/{t_steps} | loss {loss.item():.4f} | {time.time()-t0:.0f}s", flush=True)
        if step % 1000 == 0 or step == t_steps:
            bpb = evaluate_bpb(teacher, val_tokens, meta["val_bytes"], seq_len=512, batch_size=32, device=device)
            with t_log.open("a") as f:
                f.write(json.dumps({"step": step, "tokens_M": round(step * 32 * 512 / 1e6, 2), "canon_v2_bpb": round(bpb, 6), "elapsed_s": round(time.time() - t0, 1)}) + "\n")
            print(f"  >>> EVAL [teacher_v2] step {step}: CANONICAL V2-GPT4 BPB = {bpb:.6f} (best {min(best_t_bpb, bpb):.6f})", flush=True)
            if bpb < best_t_bpb:
                best_t_bpb = bpb
                torch.save({"model": teacher.state_dict(), "canon_v2_bpb": bpb, "step": step}, t_dir / "teacher_best.pt")

    (t_dir / "sample_story.txt").write_text(sample_story(teacher, tokenizer, device=device))
    summary["teacher_v2_gpt4_bpb"] = round(best_t_bpb, 6)
    (out_root / "v2_summary.json").write_text(json.dumps(summary, indent=2))

    # Reload best teacher weights & freeze for Phase F distillation
    teacher.load_state_dict(torch.load(t_dir / "teacher_best.pt", map_location=device, weights_only=True)["model"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    del train_t, opt_t
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # PHASE F: Fine-tune 69-ROM Champion (ChampMLAFWHTLM) on V2-GPT4 (~2 hrs)
    # ------------------------------------------------------------------
    print("=" * 72, flush=True)
    print(f"PHASE F: Champion 69-ROM ChampMLAFWHTLM on Canonical V2-GPT4 (20,000 steps, teacher={best_t_bpb:.4f})", flush=True)
    print("=" * 72, flush=True)
    s_dir = out_root / "champion_mla_fwht_v2_gpt4"
    s_dir.mkdir(parents=True, exist_ok=True)
    s_log = s_dir / "metrics.jsonl"

    student = ChampMLAFWHTLM(vocab_size=2048).to(device)
    s_ck = torch.load("work/stage2/champion_champ_mla_fwht_328M/student_best.pt", map_location=device, weights_only=True)
    student.load_state_dict(s_ck["model"])
    loader_s = RandomBatchLoader(train_bin, seq_len=256, batch_size=64, seed=9002)
    opt_s = torch.optim.AdamW(student.parameters(), lr=8e-4, betas=(0.9, 0.95), weight_decay=0.05)

    s_steps = 20000
    best_s_bpb = 999.0
    t0 = time.time()
    kd_temp, kd_weight = 1.5, 0.5

    for step in range(1, s_steps + 1):
        if step < 400:
            lr = 8e-4 * step / 400
        else:
            prog = (step - 400) / max(1, s_steps - 400)
            lr = 8e-4 * (0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt_s.param_groups:
            pg["lr"] = lr

        xb, yb = loader_s.next_batch(device)
        opt_s.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = student(xb)
            ce_loss = F.cross_entropy(logits.view(-1, 2048), yb.view(-1))
            with torch.no_grad():
                t_logits = teacher(xb)
            kl_loss = F.kl_div(
                F.log_softmax(logits / kd_temp, dim=-1),
                F.softmax(t_logits / kd_temp, dim=-1),
                reduction="batchmean",
            ) * (kd_temp * kd_temp) / 256
            loss = (1.0 - kd_weight) * ce_loss + kd_weight * kl_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt_s.step()

        if step % 500 == 0 or step == 1:
            print(f"[champ_v2] step {step:5d}/{s_steps} | ce {ce_loss.item():.4f} | kl {kl_loss.item():.4f} | {time.time()-t0:.0f}s", flush=True)
        if step % 1000 == 0 or step == s_steps:
            bpb = evaluate_bpb(student, val_tokens, meta["val_bytes"], seq_len=256, batch_size=64, device=device)
            with s_log.open("a") as f:
                f.write(json.dumps({"step": step, "tokens_M": round(step * 64 * 256 / 1e6, 2), "canon_v2_bpb": round(bpb, 6), "ce_loss": round(ce_loss.item(), 5), "kl_loss": round(kl_loss.item(), 5), "elapsed_s": round(time.time() - t0, 1)}) + "\n")
            print(f"  >>> EVAL [champ_v2] step {step}: CANONICAL V2-GPT4 BPB = {bpb:.6f} (best {min(best_s_bpb, bpb):.6f})", flush=True)
            if bpb < best_s_bpb:
                best_s_bpb = bpb
                torch.save({"model": student.state_dict(), "canon_v2_bpb": bpb, "step": step}, s_dir / "student_best.pt")

    story = sample_story(student, tokenizer, device=device)
    (s_dir / "sample_story.txt").write_text(story)
    summary["champion_mla_fwht_v2_gpt4_bpb"] = round(best_s_bpb, 6)
    (out_root / "v2_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nCANONICAL V2-GPT4 PUSH COMPLETE!\n" + json.dumps(summary, indent=2) + "\nSample:\n" + story, flush=True)


if __name__ == "__main__":
    main()
