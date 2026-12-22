"""Prepare raw TinyStories V2 GPT-4 byte-level streams for W8 through W13."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from common import load_tokenizer

SEP = "<|endoftext|>"
VOCAB = 4096
TEST_BYTES = (0, 2_000_000)      # First two MB of validation text
DEV_BYTES = (3_000_000, 3_200_000)


def stories(path: Path) -> list[str]:
    out = [s.strip() for s in path.read_text(encoding="utf-8").split(SEP)]
    return [s for s in out if s]


def encode_all(tok: Tokenizer, docs: list[str], sep: int, batch: int = 100_000) -> np.ndarray:
    parts = []
    for i in range(0, len(docs), batch):
        for e in tok.encode_batch(docs[i:i + batch]):
            parts.append(np.array([sep] + e.ids, dtype=np.uint16))
    return np.concatenate(parts)


def span(ids: np.ndarray, lens: np.ndarray, b0: int, b1: int) -> list[int]:
    """token range [t0, t1) whose targets cover val bytes [b0, b1); (t0, t1, bytes covered)"""
    ends = np.cumsum(lens[ids.astype(np.int64)])
    starts = ends - lens[ids.astype(np.int64)]
    t0 = int(np.searchsorted(starts, b0))
    t1 = int(np.searchsorted(ends, b1, side="right"))
    return [t0, t1, int(ends[t1 - 1] - starts[t0])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder with TinyStoriesV2-GPT4-{train,valid}.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tok-stories", type=int, default=400_000)
    ap.add_argument("--retrain-tokenizer", action="store_true", help="research only, incompatible with W13 weights")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    train = stories(src / "TinyStoriesV2-GPT4-train.txt")
    val = stories(src / "TinyStoriesV2-GPT4-valid.txt")
    print(f"stories: train {len(train):,}  val {len(val):,}  ({time.time() - t:.0f}s)", flush=True)

    if not a.retrain_tokenizer:
        tok = load_tokenizer()
    else:
        tok = _train_tok(train, a.tok_stories)
    assert tok.get_vocab_size() == VOCAB and tok.token_to_id(SEP) == 0
    if a.retrain_tokenizer:
        tok.save(str(out / "tokenizer.json"))
    print(f"tokenizer ready ({time.time() - t:.0f}s)", flush=True)
    _rest(tok, train, val, out, t, a.retrain_tokenizer)


def _train_tok(train, n):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=VOCAB, special_tokens=[SEP], initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                             show_progress=False)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(train), size=min(n, len(train)), replace=False)
    tok.train_from_iterator((train[i] for i in pick), tr)
    return tok


def _rest(tok, train, val, out, t, a_retrain):

    # byte-level BPE: each character of a token string stands for exactly one byte
    inv = {v: k for k, v in tok.get_vocab().items()}
    lens = np.array([1 if i == 0 else len(inv[i]) for i in range(VOCAB)], dtype=np.int64)
    for s in val[:2000] + train[:2000]:
        e = tok.encode(s)
        assert tok.decode(e.ids) == s, "round trip changed a story"
        assert int(lens[e.ids].sum()) == len(s.encode("utf-8")), "token byte lengths do not add up"

    v_ids = encode_all(tok, val, 0)
    t_ids = encode_all(tok, train, 0)
    raw_bytes = sum(len(s.encode("utf-8")) for s in train)
    meta = {"vocab": VOCAB, "sep_id": 0, "sep": SEP, "tok_bytes": lens.tolist(),
            "test_span": span(v_ids, lens, *TEST_BYTES), "dev_span": span(v_ids, lens, *DEV_BYTES),
            "train_tokens": int(len(t_ids)), "val_tokens": int(len(v_ids)), "train_stories": len(train),
            "val_stories": len(val), "train_bytes_per_token": raw_bytes / (len(t_ids) - len(train)),
            "prompts": [SEP, SEP + "Once upon a time", SEP + "The little dog"]}
    meta["w13_tokenizer"] = not a_retrain
    if not a_retrain:
        expected = (2_717_495, 27_630, 552_486_778, 5_577_859)
        if (len(train), len(val), len(t_ids), len(v_ids)) != expected:
            raise ValueError("story or token counts differ from the original W13 data")
        # Historical metadata stopped just before the final byte of this interval.
        # Only the first 50,000 targets of this span are used for checkpoint selection.
        if meta["dev_span"] not in ([757437, 807571, 199998], [757437, 807572, 199999]):
            raise ValueError(f"unexpected validation slice {meta['dev_span']}")
        meta["dev_span"] = [757437, 807571, 199998]
    t_ids.tofile(out / "train.bin")
    v_ids.tofile(out / "val.bin")
    (out / "meta.json").write_text(json.dumps(meta))
    print(f"train {len(t_ids)/1e6:.1f}M tokens, val {len(v_ids)/1e6:.2f}M, "
          f"{meta['train_bytes_per_token']:.2f} bytes/token ({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
