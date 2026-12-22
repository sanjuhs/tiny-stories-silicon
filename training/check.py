"""Offline CPU checks for the training code, tokenizer and released W13 tensors."""

import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from common import WEIGHTS, load_model, load_tokenizer, save_model
from model import Config, LoopedRWKV7, int8_side_params
from prepare import encode_all
from score import score
from train import STAGES, train_heads, train_trunk


def main():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    tok = load_tokenizer()
    text = ["Once upon a time", "Café 🍎"]
    assert tok.get_vocab_size() == 4096 and tok.token_to_id("<|endoftext|>") == 0
    assert tok.encode(text[0]).ids == [430, 438, 259, 398]
    assert all(tok.decode(tok.encode(s).ids) == s for s in text)
    ids = encode_all(tok, text, 0, batch=1)
    assert ids[:6].tolist() == [0, 430, 438, 259, 398, 0]
    x = torch.tensor([ids[:5].tolist()])
    dev = torch.device("cpu")
    with torch.no_grad():
        model = load_model(LoopedRWKV7(Config.w13()), WEIGHTS / "model.npz")
        assert sum(p.numel() for p in model.parameters()) == 2030848
        assert len(model.state_dict()) == 221
        model = int8_side_params(model).eval()
        state = model.init_state(1, dev)
        stream = torch.cat([model(t, state=state) for t in x.split(1, 1)], dim=1)
        batch = model(x)
        assert torch.isfinite(batch).all() and batch[0, 0].argmax().item() == 430
        torch.testing.assert_close(batch, stream, atol=1e-4, rtol=1e-4)
        nats = score(model, x.tolist(), 1 << 30, dev)
        assert np.isfinite(nats) and nats > 0
        print("PASS tokenizer, 221 tensors, BOS predicts Once, 20,480 streamed logits")
    # Exercise both optimizer paths and truncation on invented inputs with full-size layers.
    train = torch.randint(0, 4096, (1024,))
    val = np.arange(512, dtype=np.uint16)
    meta = {"dev_span": [0, 2, 2], "tok_bytes": [1] * 4096, "sep_id": 0}
    for stage in STAGES.values():
        assert stage["targets"] == stage["steps"] * stage["bs"] * (stage.get("tbptt") or stage["ctx"])
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "test.npz"
        for name in ("w8", "w12a", "w12b", "w12c", "w13"):
            a = SimpleNamespace(**STAGES[name])
            a.bs, a.ctx, a.steps = 1, 2, 2
            if name == "w13":
                a.targets = 4
                final = train_heads(trunk, a, train, dev, False)
                for k, t in trunk.state_dict().items():
                    if not k.startswith("ln_out."):
                        assert torch.equal(t, final.state_dict()[k]), k
                assert not torch.equal(final.out_proj, final.emb_proj)
                save_model(final, dest)
                load_model(LoopedRWKV7(Config.w13()), dest)
                break
            a.eval_bs, a.dev_tokens, a.tbptt = 1, 2, int(name != "w8")
            a.targets = a.steps * (a.tbptt or a.ctx)
            trunk = LoopedRWKV7(Config.w12() if a.init else Config())
            if a.init:
                load_model(trunk, dest)
            before = trunk.emb_proj.detach().clone()
            trunk = train_trunk(trunk, a, train, val, meta, dev, False)
            assert not torch.equal(before, trunk.emb_proj)
            save_model(trunk, dest)
    print("PASS five shortened stages, checkpoint reloads and head B merge")


if __name__ == "__main__":
    main()
