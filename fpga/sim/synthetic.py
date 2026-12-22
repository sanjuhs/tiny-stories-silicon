"""Close the W13 feedback loop with fresh random tensors, without a checkpoint.

Usage after check_uart.sh: python3 fpga/sim/synthetic.py --seed 13 --steps 4
The generated IDs are a wiring test. Random parameters cannot tell a story.
"""
import argparse
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

ARTY = Path(__file__).resolve().parents[1] / "arty"
sys.path.insert(0, str(ARTY))
import host
from export import export
from w13_int_ref import D, F, PASSES, RANK, VOCAB, W13IntegerChipModel


def parameters(rng):
    def matrix(m, n):
        return rng.standard_normal((m, n)).astype(np.float32) * np.float32(0.025)

    state = {"emb.weight": matrix(VOCAB, RANK),
             "emb_proj": matrix(RANK, D), "out_proj": matrix(RANK, D)}
    for name in ("ln0", "ln_out"):
        state[name + ".weight"] = np.ones(D, dtype=np.float32)
        state[name + ".bias"] = np.zeros(D, dtype=np.float32)
    shapes = {name: (D, D) for name in ("receptance", "key", "value", "output")}
    shapes.update(ffn_key=(F, D), ffn_value=(D, F))
    for name, rank in (("w", 32), ("a", 32), ("v", 32), ("g", 96)):
        shapes[name + "1"] = (rank, D)
        shapes[name + "2"] = (D, rank)
    for name, shape in shapes.items():
        state[f"blocks.0.{name}.weight"] = matrix(*shape)
    for i in range(PASSES):
        for key in "ln1_w ln1_b ln2_w ln2_b x_r x_w x_k x_v x_a x_g w0 a0 v0 k_k k_a r_k lnx_w lnx_b fx_k".split():
            center = 1 if key.endswith("_w") or key == "k_k" else 0.5 if "x_" in key else 0
            state[f"vecs.{i}.{key}"] = rng.normal(center, .08, D).astype(np.float32)
        for key in ("r", "k", "v", "o", "fk", "fv"):
            state[f"gains.{i}.{key}"] = rng.normal(0, .05, F if key == "fk" else D).astype(np.float32)
    return state


def check(args):
    sim = args.sim.resolve()
    if not sim.is_file():
        raise SystemExit("Build the simulator first using bash fpga/arty/check_uart.sh")
    rng = np.random.default_rng(args.seed)
    model = W13IntegerChipModel(sd=parameters(rng))
    state, token = model.init_state(), 0
    with tempfile.TemporaryDirectory() as folder:
        export(model, Path(folder))
        old = Path.cwd()
        try:
            os.chdir(folder)  # the RTL only sees the temporary ROMs
            with host.link(SimpleNamespace(port=None, sim=sim)) as link:
                for i in range(args.steps):
                    features, shift, _ = model.step_features(token, state)
                    scores = host.project(link, features, shift)
                    host.compare(f"Step {i}", scores, model.score_features(features, shift))
                    if scores.min() == scores.max():
                        raise RuntimeError("Uninformative constant score vector")
                    selected = host.sample(scores, rng)
                    print(f"{i + 1}  token {token} -> {selected}  shift {shift}  scores {scores.min()}..{scores.max()}")
                    token = selected
        finally:
            os.chdir(old)
    print(f"PASS synthetic loop, {args.steps * VOCAB} scores, {PASSES} host passes per step")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", type=Path, default=ARTY / "build/obj_dir/Varty_top")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--steps", type=int, default=4)
    args = parser.parse_args()
    if args.steps < 1 or args.seed < 0:
        parser.error("Choose positive steps and a nonnegative seed")
    check(args)
