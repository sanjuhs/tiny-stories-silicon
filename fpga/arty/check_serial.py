"""Run the physical port client against Verilated UART pins via a Unix PTY."""
import os
from pathlib import Path
import pty
import subprocess
from types import SimpleNamespace
import probe
import tty

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / 'build'


def main():
    master, slave = pty.openpty()
    try:
        tty.setraw(slave)
        with subprocess.Popen([BUILD / 'obj_dir/Varty_top'], cwd=BUILD,
                              stdin=master, stdout=master) as rtl:
            try:
                # macOS PTYs lack IOSSIOSPEED. PTYs move bytes without baud timing.
                # The C++ driver independently clocks each UART bit for 100 cycles.
                probe.check(SimpleNamespace(port=os.ttyname(slave)), baud=9600)
                print("PASS serial client via pseudo-terminal to RTL. No USB hardware involved.")
            finally:
                rtl.terminate()
                rtl.wait(timeout=5)
    finally:
        os.close(master)
        os.close(slave)


if __name__ == '__main__':
    main()
