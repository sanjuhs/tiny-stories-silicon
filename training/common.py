"""One tokenizer and one checkpoint format across training and scoring."""

import hashlib
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE.parent / "weights" / "w13"
VOCAB_SHA256 = "6da709f5b36a95ce737f3ee9e08ecc28b14b6252e764a529292aa58fbf5b364d"


def load_tokenizer():
    path = WEIGHTS / "data_raw" / "tokenizer.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != VOCAB_SHA256:
        raise ValueError("Expected the released W13 tokenizer")
    return Tokenizer.from_file(str(path))


def load_model(model, path):
    import torch
    expected = model.state_dict()
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != set(expected):
            raise ValueError("checkpoint tensor names do not match this stage")
        state = {k: torch.from_numpy(data[k]) for k in expected}
    for k, t in state.items():
        if t.dtype != expected[k].dtype or t.shape != expected[k].shape or not torch.isfinite(t).all():
            raise ValueError(f"invalid checkpoint tensor {k}")
    model.load_state_dict(state)
    return model


def save_model(model, path):
    state = {k: t.detach().cpu().numpy() for k, t in model.state_dict().items()}
    if not all(np.isfinite(v).all() for v in state.values()):
        raise ValueError("nonfinite output weights")
    np.savez(path, **state)
