"""Stand-alone serial smoke test. The optional fixture uses no model data."""
import argparse
from functools import reduce
from operator import xor
from pathlib import Path
from random import Random
import struct
import subprocess

BUILD = Path(__file__).resolve().parent / "build"


def fixture(seed):
    """Generate synthetic test data only in a fresh, separate build directory."""
    BUILD.mkdir(exist_ok=True)
    for name in ("weights.hex", "scales.hex", "bos-input.bin", "bos-scores.bin", "arty_w13.bit"):
        if (BUILD / name).exists():
            raise SystemExit("Refusing to overwrite an existing build. Use a fresh copy.")
    rng = Random(seed)
    x = [rng.randrange(-128, 128) for _ in range(128)]
    shift = 11
    expected = []
    with (BUILD / "weights.hex").open("x") as rom, (BUILD / "scales.hex").open("x") as scales:
        for _ in range(4096):
            row = [rng.randrange(-8, 8) for _ in x]
            multiplier = rng.randrange(1, 32768)
            for i in range(0, 128, 8):
                rom.write("".join(f"{v & 15:x}" for v in reversed(row[i:i+8])) + "\n")
            scales.write(f"{multiplier:04x}\n")
            dot = sum(a * b for a, b in zip(x, row))
            expected.append((dot * multiplier + (1 << (shift - 1))) >> shift)
    (BUILD / "bos-input.bin").write_bytes(struct.pack("<B128b", shift, *x))
    (BUILD / "bos-scores.bin").write_bytes(struct.pack("<4096i", *expected))
    print("Synthetic fixture created. Use this for interface checks only.")


def check(args, baud=1_000_000):
    payload = (BUILD / "bos-input.bin").read_bytes()
    scores = (BUILD / "bos-scores.bin").read_bytes()
    if len(payload) != 129 or len(scores) != 16384:
        raise SystemExit("Malformed test data")
    request = b"\xa5\x5a" + payload + bytes([reduce(xor, payload)])
    if args.port:
        from serial import Serial
        with Serial(args.port, baud, timeout=5, write_timeout=5) as link:
            link.reset_input_buffer()
            link.write(request)
            link.flush()
            reply = link.read(16387)
    else:
        reply = subprocess.run([str(args.sim.resolve())], cwd=BUILD, input=request,
                               stdout=subprocess.PIPE, timeout=60, check=True).stdout
    if len(reply) != 16387 or reply[:2] != b"\x5a\xa5" or reduce(xor, reply[2:]):
        raise SystemExit("Incomplete or invalid response")
    if reply[2:-1] != scores:
        raise SystemExit("Score mismatch. Check that the programmed ROMs match this fixture.")
    print("PASS 4096/4096 scores and frame bytes matched the local test fixture")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixture", action="store_true")
    mode.add_argument("--port")
    mode.add_argument("--sim", type=Path)
    parser.add_argument("--seed", type=int, help="Choose your own synthetic test case with --fixture")
    args = parser.parse_args()
    if args.seed is not None and not args.fixture:
        parser.error("--seed requires --fixture")
    if args.fixture:
        fixture(13 if args.seed is None else args.seed)
    else:
        check(args)
