"""Challenge the compiled RTL with a one-weight change in a disposable ROM copy."""
from pathlib import Path
from functools import reduce
from operator import xor
import argparse
import struct
import subprocess
import tempfile


def score(words, scales, payload, row):
    shift, *x = struct.unpack("<B128b", payload)
    dot = 0
    for col in range(128):
        packed = int(words[16*row + col//8], 16)
        nibble = (packed >> (4*(col % 8))) & 15
        dot += x[col] * (nibble if nibble < 8 else nibble-16)
    rounded = dot * int(scales[row], 16) + ((1 << shift) >> 1)
    return ((rounded >> shift) + (1 << 31)) % (1 << 32) - (1 << 31)


def main(exe):
    source = Path(__file__).resolve().parent / 'build'
    payload = (source / 'bos-input.bin').read_bytes()
    golden = struct.unpack('<4096i', (source / 'bos-scores.bin').read_bytes())
    words = (source / 'weights.hex').read_text().splitlines()
    scales = (source / 'scales.hex').read_text().splitlines()
    frame = bytes([0xa5, 0x5a]) + payload + bytes([reduce(xor, payload)])
    row = max(range(4096), key=golden.__getitem__)
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        (tmp / 'scales.hex').write_text('\n'.join(scales) + '\n')

        def run():
            # Only the two ROMs are present in the simulator's working directory.
            (tmp / 'weights.hex').write_text('\n'.join(words) + '\n')
            reply = subprocess.run([str(exe)], cwd=tmp, input=frame, stdout=subprocess.PIPE,
                                   check=True, timeout=60).stdout
            if len(reply) != 16387 or reply[:2] != b'\x5a\xa5' or reduce(xor, reply[2:]):
                raise ValueError('Bad response')
            return struct.unpack('<4096i', reply[2:-1])

        original = run()
        if original != golden or score(words, scales, payload, row) != original[row]:
            raise ValueError('Original RTL result failed baseline check')
        for col in range(128):
            i, bit = 16*row + col//8, 4*(col % 8)
            saved = words[i]
            word = int(saved, 16)
            before = (word >> bit) & 15
            before = before if before < 8 else before-16
            after = before + 1 if before < 7 else 6
            words[i] = f'{(word & ~(15 << bit)) | ((after & 15) << bit):08x}'
            prediction = score(words, scales, payload, row)
            if prediction != original[row]:
                break
            words[i] = saved
        else:
            raise ValueError('No detectable mutation for this input')
        changed = run()
        differences = [n for n in range(4096) if original[n] != changed[n]]
        if differences != [row] or changed[row] != prediction:
            raise ValueError(f'Unexpected response to a single weight change at {row}, {col}')
        words[i] = saved
        if run() != golden:
            raise ValueError('Original scores did not return after restoring the weight')
        print(f'PASS row={row} column={col} weight={before}->{after} '
              f'original={original[row]} predicted={prediction} RTL={changed[row]} '
              'unchanged=4095 restored=4096')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('simulator', type=Path)
    main(parser.parse_args().simulator.resolve())
