"""Resume this run on physical GPUs 1 and 3 after the user's approval."""

from pathlib import Path
import fcntl
import sys
import traceback

import run_full
from run_with_gpu3 import inventory


if __name__ == "__main__":
    run = Path(sys.argv[1]).resolve()
    run_full.gpu.inventory = inventory
    with (run / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run_full.controller(run)
        except Exception:
            run_full.status(run, "failed", error=traceback.format_exc())
            raise
