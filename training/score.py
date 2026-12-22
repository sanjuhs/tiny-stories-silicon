"""Cold-start TinyStories scoring with the W13 dx2 software arithmetic."""

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from common import WEIGHTS, load_model, load_tokenizer
from model import Config, LoopedRWKV7, int8_side_params
from prepare import stories


def chunks(ids: list[int], ctx: int):
    """(input ids, index of the first scored target) windows covering every target once."""
    n = len(ids)
    if n <= ctx:
        return [(ids, 0)]
    out, stride = [(ids[:ctx], 0)], ctx // 2
    end = ctx
    while end < n:
        e = min(end + stride, n)
        s = e - ctx
        out.append((ids[s:e], end - 1 - s))  # targets ids[end:e] sit at logit positions end-1-s ...
        end = e
    return out


def score(logits_fn, seqs: list[list[int]], ctx: int, dev, max_tokens: int = 32768) -> float:
    """Total nats over every target token (positions 1..n-1 of each sequence)."""
    work = [c for s in seqs for c in chunks(s, ctx)]
    work.sort(key=lambda c: len(c[0]))
    total, i = 0.0, 0
    while i < len(work):
        L = len(work[i][0])
        j = i
        while j < len(work) and (j - i + 1) * len(work[j][0]) <= max_tokens:
            j += 1
        j = max(j, i + 1)
        batch = work[i:j]
        L = max(len(c[0]) for c in batch)
        x = torch.zeros(len(batch), L, dtype=torch.long)
        mask = torch.zeros(len(batch), L - 1, dtype=torch.bool)
        for b, (ids, first) in enumerate(batch):
            x[b, : len(ids)] = torch.tensor(ids)
            mask[b, first : len(ids) - 1] = True
        x, mask = x.to(dev), mask.to(dev)
        lp = F.log_softmax(logits_fn(x)[:, :-1].float(), -1)
        nll = -lp.gather(-1, x[:, 1:, None])[..., 0]
        total += float(nll[mask].cpu().double().sum())
        i = j
    return total


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("validation", type=Path, help="TinyStoriesV2-GPT4-valid.txt")
    ap.add_argument("--model", type=Path, default=WEIGHTS / "model.npz")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--stories", type=int, default=1)
    ap.add_argument("--skip", type=int, default=10000)
    ap.add_argument("--max-tokens", type=int, default=32768)
    a = ap.parse_args()
    if min(a.stories, a.max_tokens) < 1 or a.skip < 0:
        ap.error("provide positive story and token limits, and a nonnegative offset")
    batch = stories(a.validation)[a.skip:a.skip + a.stories]
    if len(batch) != a.stories:
        ap.error("validation file does not cover the requested slice")
    tok = load_tokenizer()
    seqs = [[0] + tok.encode(s).ids for s in batch]
    if any(tok.decode(ids[1:]) != s for ids, s in zip(seqs, batch)):
        raise ValueError("tokenizer round-trip failed")
    size = sum(len(s.encode("utf-8")) for s in batch)
    tokens = sum(len(ids) - 1 for ids in seqs)
    if (a.skip, a.stories) == (10000, 5000) and (size, tokens) != (3952130, 991224):
        raise ValueError("benchmark input changed")
    model = load_model(LoopedRWKV7(Config.w13()), a.model)
    model = int8_side_params(model).eval().to(a.device)
    nats = score(model, seqs, 1 << 30, a.device, a.max_tokens)
    if not math.isfinite(nats):
        raise ValueError("nonfinite score")
    print(json.dumps(dict(skip=a.skip, stories=a.stories, raw_bytes=size, tokens_scored=tokens,
                          bits_per_byte=nats / math.log(2) / size), indent=2))


if __name__ == "__main__":
    main()
