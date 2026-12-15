"""TinyStories data & byte-level BPE tokenizer utilities for Goal A (Colab / RunPod).

Downloads TinyStoriesV2-GPT4 from HuggingFace (`roneneldan/TinyStories`), trains
exact byte-level BPE tokenizers for V=2048 and V=4096, and caches uint16 token arrays
plus exact UTF-8 byte counts for apples-to-apples BPB evaluation.
"""

import json
import os
from pathlib import Path
from typing import Tuple
import numpy as np
import torch


def prepare_tinystories(
    out_dir: str = "work/data",
    vocab_size: int = 2048,
    max_train_stories: int = 500_000,
    val_stories: int = 5_000,
) -> Tuple[Path, Path, Path, dict]:
    """Download TinyStories, train BPE tokenizer, and cache train/val uint16 token arrays."""
    from datasets import load_dataset
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    base = Path(out_dir)
    base.mkdir(parents=True, exist_ok=True)
    tok_path = base / f"bpe_{vocab_size}.json"
    train_bin = base / f"train_v{vocab_size}.npy"
    val_bin = base / f"val_v{vocab_size}.npy"
    meta_path = base / f"meta_v{vocab_size}.json"

    if tok_path.exists() and train_bin.exists() and val_bin.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        print(f"[data] Reusing cached V={vocab_size} dataset ({meta['train_tokens']:,} train tok, {meta['val_bytes']:,} val bytes)")
        return tok_path, train_bin, val_bin, meta

    print(f"[data] Loading roneneldan/TinyStories from HuggingFace...")
    ds = load_dataset("roneneldan/TinyStories")
    train_texts = ds["train"]["text"][:max_train_stories]
    val_texts = ds["validation"]["text"][:val_stories]

    if not tok_path.exists():
        print(f"[data] Training byte-level BPE tokenizer (V={vocab_size})...")
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=["<|endoftext|>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tokenizer.train_from_iterator(train_texts[:100_000], trainer=trainer)
        tokenizer.save(str(tok_path))
    else:
        tokenizer = Tokenizer.from_file(str(tok_path))

    eos_id = tokenizer.token_to_id("<|endoftext|>")
    assert eos_id is not None

    def _encode_split(texts):
        ids = []
        total_bytes = 0
        for batch_start in range(0, len(texts), 4096):
            batch = texts[batch_start : batch_start + 4096]
            for s in batch:
                total_bytes += len(s.encode("utf-8")) + 1
            encs = tokenizer.encode_batch(batch)
            for e in encs:
                ids.extend(e.ids)
                ids.append(eos_id)
        return np.array(ids, dtype=np.uint16), total_bytes

    print(f"[data] Encoding {len(train_texts):,} train stories and {len(val_texts):,} val stories...")
    train_arr, train_bytes = _encode_split(train_texts)
    val_arr, val_bytes = _encode_split(val_texts)

    np.save(train_bin, train_arr)
    np.save(val_bin, val_arr)
    meta = {
        "vocab_size": vocab_size,
        "eos_id": eos_id,
        "train_stories": len(train_texts),
        "train_tokens": int(len(train_arr)),
        "train_bytes": int(train_bytes),
        "val_stories": len(val_texts),
        "val_tokens": int(len(val_arr)),
        "val_bytes": int(val_bytes),
        "bytes_per_token_val": round(val_bytes / max(len(val_arr), 1), 4),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[data] Cached V={vocab_size}: {meta['train_tokens']:,} train tokens, {meta['val_bytes']:,} val bytes ({meta['bytes_per_token_val']} B/tok)")
    return tok_path, train_bin, val_bin, meta


class RandomBatchLoader:
    """Fast contiguous random-window batch loader over a uint16 numpy token array."""

    def __init__(self, npy_path: Path, seq_len: int = 512, batch_size: int = 32, seed: int = 42):
        self.data = np.load(npy_path, mmap_mode="r")
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)
        self.max_start = len(self.data) - seq_len - 1

    def next_batch(self, device: str = "cuda"):
        starts = self.rng.integers(0, self.max_start, size=self.batch_size)
        x = np.stack([self.data[s : s + self.seq_len] for s in starts]).astype(np.int64)
        y = np.stack([self.data[s + 1 : s + 1 + self.seq_len] for s in starts]).astype(np.int64)
        return torch.from_numpy(x).to(device, non_blocking=True), torch.from_numpy(y).to(device, non_blocking=True)


@torch.no_grad()
def sample_story(model, tokenizer, prompt: str = "Once upon a time, a little girl named Lily",
                 max_new_tokens: int = 120, temperature: float = 0.85, top_k: int = 8, device: str = "cuda") -> str:
    """Generate a TinyStories sample using top-8 sampling (matching chip hardware sampler)."""
    model.eval()
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    ids = tokenizer.encode(prompt).ids
    x = torch.tensor([ids], dtype=torch.long, device=device)
    for _ in range(max_new_tokens):
        with torch.amp.autocast(device_type="cuda" if "cuda" in device else "cpu", dtype=torch.bfloat16):
            logits = model(x[:, -512:])[:, -1, :] / max(temperature, 1e-4)
        vals, idx = torch.topk(logits, k=min(top_k, logits.size(-1)))
        probs = torch.softmax(vals.float(), dim=-1)
        nxt = idx.gather(-1, torch.multinomial(probs, 1))
        if eos_id is not None and nxt.item() == eos_id:
            break
        x = torch.cat([x, nxt], dim=1)
    return tokenizer.decode(x[0].tolist())
