"""Resume this scan using the user's one-run GPU 3 authorization."""

from pathlib import Path
import subprocess
import sys

import run_scan


def inventory():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.free",
         "--format=csv,noheader,nounits"], text=True)
    fields = (tuple(part.strip() for part in row.split(",")) for row in output.splitlines())
    return [(int(index), uuid, int(free)) for index, uuid, free in fields if index in ("1", "3")]


if __name__ == "__main__":
    run_scan.inventory = inventory
    run_scan.supervise(Path(sys.argv[1]).resolve())
