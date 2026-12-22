"""Run one recorded W8/W12 trunk stage or the W13 head comparison and export."""

import argparse
import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from common import HERE, load_model, save_model
from heads import Heads, export_b
from model import Config, LoopedRWKV7, int8_side_params

STAGES = json.loads((HERE / "stages.json").read_text())


def autocast(dev):
    return torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda")


@torch.no_grad()
def evaluate(model, val, span, lens, pad_id, dev, bs, max_tokens, T=256):
    """Training selection metric. Score the second half of each validation window."""
    was = model.training
    model.eval()
    t0, t1, chars = span
    if max_tokens:
        t1 = min(t1, t0 + max_tokens)
        chars = int(lens[np.asarray(val[t0:t1], dtype=np.int64)].sum())
    h = T // 2
    valp = np.concatenate([np.full(T, pad_id, np.int64), np.asarray(val[: t1 + T + 1], dtype=np.int64)])
    first, last = t0 + T, t1 + T
    starts = first - (T - h + 1) + np.arange(0, last - first, h)
    nll, correct, n, nch = 0.0, 0, 0, 0
    lens_t = torch.from_numpy(lens).to(dev)
    for i in range(0, len(starts), bs):
        s = starts[i:i + bs]
        win = torch.from_numpy(np.stack([valp[j:j + T + 1] for j in s])).to(dev)
        with autocast(dev):
            logits = model(win[:, :-1])
        logits = logits[:, -h:].float()
        y = win[:, 1:][:, -h:]
        tpos = torch.from_numpy(s[:, None] + np.arange(T - h + 1, T + 1)[None]).to(dev)
        keep = tpos < last
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none")
        nll += ce[keep.reshape(-1)].sum().item()
        top = logits.argmax(-1)
        correct += ((top == y) & keep).sum().item()
        n += keep.sum().item()
        nch += lens_t[y][keep].sum().item()
    model.train(was)
    assert n == t1 - t0 and nch == chars, (n, t1 - t0, nch, chars)
    bits = nll / math.log(2)
    res = {"bits_per_token": bits / n, "bpc": bits / nch, "top1": correct / n, "tokens": n, "chars": nch}
    return res


def train_trunk(model, args, train, val, meta, dev, compile_model):
    if model.c.shared_state and compile_model:
        model.compile_token_step()
    fwd = torch.compile(model) if compile_model and not model.c.shared_state else model
    mats = list(model.blocks.parameters())
    mat_ids = {id(p) for p in mats}
    side = [p for p in model.parameters() if id(p) not in mat_ids]
    groups = [{"params": mats, "weight_decay": args.wd}, {"params": side, "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), eps=1e-8, fused=dev.type == "cuda")
    W = args.tbptt or args.ctx
    n_win = args.ctx // W
    steps = args.steps
    warm = min(args.warmup, steps // 10)
    assert args.ctx % W == 0 and args.targets == steps * args.bs * W

    def lr_mult(s):
        if s < warm:
            return (s + 1) / warm
        prog = (s - warm) / max(1, steps - warm)
        return 0.1 + 0.45 * (1 + math.cos(math.pi * prog))

    gen = torch.Generator(device=dev).manual_seed(args.seed)
    ar = torch.arange(W + 1, device=dev)
    best = {"bpc": float("inf"), "step": 0}
    every = max(1, steps // args.evals)
    for step in range(1, steps + 1):
        for group in opt.param_groups:
            group["lr"] = args.lr * lr_mult(step - 1)
        seg = (step - 1) % n_win
        if seg == 0:
            s = torch.randint(0, len(train) - args.ctx - 1, (args.bs,), device=dev, generator=gen)
            tstate = model.init_state(args.bs, dev, grad=True) if n_win > 1 else None
        win = train[(s + seg * W)[:, None] + ar[None]].long()
        x, y = win[:, :-1], win[:, 1:]
        with autocast(dev):
            logits = fwd(x) if tstate is None else model(x, state=tstate)
        loss = F.cross_entropy(logits.float().flatten(0, 1), y.reshape(-1))
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if tstate is not None:
            model.detach_state(tstate)
        if step % every == 0 or step in (50, steps):
            r = evaluate(model, val, meta["dev_span"], np.array(meta["tok_bytes"]), meta["sep_id"],
                         dev, args.eval_bs, args.dev_tokens, T=min(256, args.ctx))
            if r["bpc"] < best["bpc"]:
                best = {"bpc": r["bpc"], "step": step, "state": copy.deepcopy(model.state_dict())}
            print(args.name, step, "dev BPB", r["bpc"], "best step", best["step"], flush=True)
    model.load_state_dict(best["state"])
    return model


def train_heads(trunk, args, train, dev, compile_model):
    """Fit A, B and C on the same hidden vectors. Export the historical choice B."""
    model = int8_side_params(copy.deepcopy(trunk)).to(dev).eval().requires_grad_(False)
    if compile_model:
        model.compile_token_step()
    table = model.emb_table().detach()
    heads = Heads(model).to(dev)
    opt = torch.optim.AdamW(heads.parameters(), lr=args.lr, weight_decay=args.wd)
    gen = torch.Generator().manual_seed(args.seed)
    assert args.targets == args.steps * args.bs * args.ctx
    for step in range(1, args.steps + 1):
        rate = min(1.0, step / args.warmup) * (0.1 + 0.45 * (1 + math.cos(math.pi * step / args.steps)))
        for group in opt.param_groups:
            group["lr"] = args.lr * rate
        s = torch.randint(0, len(train) - args.ctx - 1, (args.bs,), generator=gen)
        win = train[s[:, None] + torch.arange(args.ctx + 1)[None]].to(dev)
        with torch.no_grad(), autocast(dev):
            h = model.hidden(win[:, :-1]).float()
        lp = heads.logp(h.reshape(-1, model.c.d), table)
        y = win[:, 1:].reshape(-1)
        losses = {k: F.nll_loss(lp[k], y) for k in "ABC"}
        opt.zero_grad(set_to_none=True)
        loss = sum(losses.values())
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"non-finite head loss at {step}")
        loss.backward()
        opt.step()
        if step % 25 == 0 or step == args.steps:
            print(args.name, step, {k: x.item() / math.log(2) for k, x in losses.items()}, flush=True)
    return export_b(trunk, heads.cpu())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--data", type=Path, default=HERE / "work" / "data")
    parser.add_argument("--work", type=Path, default=HERE / "work")
    parser.add_argument("--no-compile", action="store_true")
    a = parser.parse_args()
    args = SimpleNamespace(**STAGES[a.stage])
    if not torch.cuda.is_available():
        parser.error("Full training needs CUDA. For a local CPU test use python check.py.")
    dev = torch.device("cuda")
    a.work.mkdir(exist_ok=True, parents=True)
    dest = a.work / f"{a.stage}.npz"
    if dest.exists():
        parser.error(f"{dest} exists. Use a fresh work directory or move that file.")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    meta = json.loads((a.data / "meta.json").read_text())
    if not meta.get("w13_tokenizer"):
        parser.error("Use prepare.py with the released tokenizer")
    data = np.memmap(a.data / "train.bin", dtype=np.uint16, mode="r")
    if a.stage == "w13":
        trunk = load_model(LoopedRWKV7(Config.w12()), a.work / f"{args.init}.npz")
        result = train_heads(trunk, args, torch.from_numpy(data.astype(np.int64)), dev, not a.no_compile)
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        model = LoopedRWKV7(Config.w12() if args.init else Config())
        if args.init:
            load_model(model, a.work / f"{args.init}.npz")
        val = np.memmap(a.data / "val.bin", dtype=np.uint16, mode="r")
        train = torch.from_numpy(data.astype(np.int16)).to(dev)
        result = train_trunk(model.to(dev), args, train, val, meta, dev, not a.no_compile)
    save_model(result, dest)
    print("Saved", dest)


if __name__ == "__main__":
    main()
