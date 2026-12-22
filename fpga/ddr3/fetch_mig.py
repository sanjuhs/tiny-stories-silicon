"""Verify and stage Digilent's original Arty A7-100T Rev E.0 MIG preset."""
import hashlib
from pathlib import Path
import subprocess
import sys


REV = "d8d43ed9f3f7e367ee3de82782ed601d88305677"
URL = (f"https://raw.githubusercontent.com/Digilent/vivado-boards/{REV}/"
       "new/board_files/arty-a7-100/E.0/1.0/mig.prj")
SHA256 = "914a9e4bb1b3002837592944cdf49f8dfbaf4d112552dd8b5be48602ff1ac329"


def main():
    if len(sys.argv) > 2:
        raise SystemExit("Usage: python3 fetch_mig.py [path/to/mig.prj]")
    if len(sys.argv) == 2:
        data = Path(sys.argv[1]).read_bytes()
    else:
        data = subprocess.check_output(["curl", "-fsSL", "--max-time", "30", URL])
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise SystemExit("Preset differs from the pinned Digilent version. No file staged.")
    output = Path(__file__).resolve().parent / "build" / "mig.prj"
    output.parent.mkdir(exist_ok=True)
    output.write_bytes(data)
    print(f"Verified Digilent preset {SHA256} in {output}")


if __name__ == "__main__":
    main()
