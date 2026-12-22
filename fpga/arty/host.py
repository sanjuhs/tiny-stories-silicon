#!/usr/bin/env python3
"""Run W13 recurrence on this host and the final vocabulary projection on RTL."""
import argparse
from contextlib import contextmanager
from functools import reduce
from operator import xor
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from w13_int_ref import ONE, MODEL_ROOT, RANK, TOK_PATH, VOCAB, W13IntegerChipModel


@contextmanager
def link(args):
    if args.port:
        try:
            from serial import Serial
        except ImportError:
            raise SystemExit("Install pyserial for --port, or use --sim.") from None
        with Serial(args.port, 1_000_000, timeout=5, write_timeout=5) as port:
            port.reset_input_buffer()
            yield port, port
        return

    with subprocess.Popen([str(args.sim.resolve())], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as sim:
        try:
            yield sim.stdin, sim.stdout
        finally:
            sim.stdin.close()  # EOF tells the simulation to finish.
            try:
                sim.wait(timeout=5)
            except subprocess.TimeoutExpired:
                sim.kill()
                raise RuntimeError("Simulator did not stop after EOF") from None
        if sim.returncode:
            raise RuntimeError(f"Simulator exited with status {sim.returncode}")


def project(streams, features, shift):
    if features.shape != (RANK,) or np.any((features < -128) | (features > 127)):
        raise ValueError(f"Expected {RANK} signed bytes")
    if not 0 <= shift <= 31:
        raise ValueError(f"Unsupported projection shift {shift}")
    writer, reader = streams
    payload = bytes([shift]) + features.astype(np.int8).tobytes()
    writer.write(b"\xa5\x5a" + payload + bytes([reduce(xor, payload)]))
    writer.flush()
    size = 2 + 4 * VOCAB + 1
    frame = reader.read(size)
    if len(frame) != size:
        raise RuntimeError(f"Short response ({len(frame)}/{size} bytes), timeout or EOF")
    if frame[:2] != b"\x5a\xa5":
        raise RuntimeError(f"Bad response header {frame[:2].hex()}")
    if reduce(xor, frame[2:]):
        raise RuntimeError("Bad response checksum")
    return np.frombuffer(frame, dtype="<i4", count=VOCAB, offset=2)


def compare(label, scores, reference):
    if reference.shape != (VOCAB,):
        raise ValueError(f"{label} needs {VOCAB} reference scores")
    bad = np.flatnonzero(scores != reference)
    if bad.size:
        i = bad[0]
        raise RuntimeError(f"{label} mismatch at row {i}, got {scores[i]}, "
                           f"expected {reference[i]} ({bad.size} differing rows)")


def sample(scores, rng):
    # Match the reference's top-eight order, temperature and seed sequence.
    ids = np.argsort(scores)[-8:]
    top = scores[ids].astype(np.float64)
    weights = np.exp((top - top.max()) / ONE / 0.85)
    return int(rng.choice(ids, p=weights / weights.sum()))


def run(args):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(TOK_PATH))
    model = W13IntegerChipModel()
    saved = np.fromfile(MODEL_ROOT / "bos_logits_q11.i32", dtype="<i4")
    state = model.init_state()
    ids = tokenizer.encode(args.prompt, add_special_tokens=False).ids
    rng = np.random.default_rng(args.seed)

    with link(args) as streams:
        def step(tid, label, verify):
            features, shift, _ = model.step_features(tid, state)
            scores = project(streams, features, shift)
            if verify:
                compare(label, scores, model.score_features(features, shift))
            return scores

        scores = step(0, "BOS reference", True)
        compare("BOS archive", scores, saved)
        word = tokenizer.decode([int(scores.argmax())])
        print(f"PASS BOS {VOCAB}/{VOCAB} match reference and archive, top word {word!r}", flush=True)
        if args.self_test:
            random = np.random.default_rng(13).integers(-128, 128, RANK, dtype=np.int32)
            for x, sh in [(np.full(RANK, -128), 0), (np.full(RANK, 127), 31), (random, 12)]:
                compare(f"Shift {sh}", project(streams, x, sh), model.score_features(x, sh))
            print("PASS three signed projection tests", flush=True)

        for i, tid in enumerate(ids):
            scores = step(tid, f"Prompt {i}", args.verify)
        generated = []
        for i in range(args.tokens):
            tid = sample(scores, rng)
            if tid == 0:
                break
            generated.append(tid)
            if i + 1 < args.tokens:
                scores = step(tid, f"Continuation {i}", args.verify)
        if args.verify:
            print(f"PASS all projection requests for {len(ids)} prompt and {len(generated)} generated tokens")
        print(tokenizer.decode(ids + generated))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    endpoint = parser.add_mutually_exclusive_group(required=True)
    endpoint.add_argument("--port", help="Arty USB UART device, 1 Mbaud")
    endpoint.add_argument("--sim", type=Path, help="Binary pipe simulation executable")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--tokens", type=int, default=1, help="Maximum new tokens, zero checks BOS only without a prompt")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--verify", action="store_true", help="Check every prompt and generation request")
    parser.add_argument("--self-test", action="store_true", help="Check three extra signed input vectors")
    args = parser.parse_args()
    if args.tokens < 0 or args.seed < 0:
        parser.error("--tokens and --seed must be nonnegative")
    try:
        run(args)
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(f"FAIL {exc}") from None
